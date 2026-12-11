# Description: 一条抓取流程：悬停 → 拍照 → 检测 → 平面 → 计划 → 下爪 → 合爪 → 抬起。
# **真机这一份**：走位回调（servo）由外面注入，抓取几何（grasp / motion）原地不动。
# 状态一律从 client（话题）来，本地模型只出现在 IK 求解里。
#
# **"看"那一块不在本文件里，也不再在技能里**：检测、承托面拟合、顶面提取、"框和角度
# 换算成三维"都在视觉服务 `robonix/service/perception/grasp_geometry/locate`（见
# grasp_skill/vision_service.py）。本文件只做两件事：把"找什么"发过去、把回来的
# **相机系**结果搬到基座系。视觉算法改了重启服务即可（一秒），不用重启 rbnx。
#
# **本文件不订阅任何图像话题**：帧在服务那边取，技能端没有相机依赖。
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

import grasp
import motion
from grasp_skill import vision_service

# 多观察位扫描的规划器（纯 numpy，不碰硬件/相机/服务）：标称拍照位"这一眼没量出来"时，
# 它算几个换着看的观察位。**模块缺失不许拖垮抓取**——扫描是补救措施，不是必要条件：
# 旧包里没有这个文件时整条流程照旧，只是少一层"换个角度再看"。
try:
    import observe_scan
except ImportError:                              # 只可能是没同步到旧包的部署
    observe_scan = None

# 几何预筛：发 VLM 之前先用 FK + 内参 + 支撑面算一眼"这个视角能不能看到工作区"，
# 看不到就不走位、不调 VLM。和扫描本身一样是补救层：模块缺失或算不出来都 fail-open。
try:
    import look_gate
except ImportError:
    look_gate = None

# 与技能其它模块同一个 logger，落在同一个技能日志里（见 atlas_bridge）
log = logging.getLogger("depth_grasp")


def to_base(camera_base, point) -> np.ndarray:
    """相机系的一点 → 基座系。方向（法线/长轴/闭合）不走路，要调用方自己转。"""
    return (np.asarray(camera_base, dtype=float) @ np.r_[np.asarray(point, dtype=float), 1.0])[:3]


def orientation_gap_deg(a, b) -> float:
    """两个姿态之间差多少度（把旋转差折算成一个转轴一个角）。"""
    cosine = (np.trace(np.asarray(a, dtype=float).T @ np.asarray(b, dtype=float)) - 1.0) / 2.0
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def retryable_measurement_failure(error) -> bool:
    """这一眼失败，值不值得**换个观察位再看一眼**。

    只有"服务收到了帧、但这一眼没量出来"（物体不在画面/承托面量不到）值得换角度；
    连不上或超时（transport）、服务非 200（server）、传参不合法（request）换多少角度
    都一样，白走几趟几秒还耽误时间。分类在 vision_service.VisionError.kind 里。

    kind 是视觉客户端给的；没有 kind 时退回文案判断（失败分支里那句
    "这一眼没量出来" 是测量类失败的前缀），保证不同版本的客户端都能分类。
    """
    kind = getattr(error, "kind", None)
    if kind is not None:
        return kind == "measurement"
    return "这一眼没量出来" in str(error)


# 锚点/扫描位去重阈值（度）：与已经看过的位姿每个关节都差不到这么多，就算同一个位姿，
# 不重复走过去——多锚点时人可能把锚点写成标称位、或某个扫描位刚好撞上，重复走纯浪费。
_ANCHOR_SAME_DEG = 1.0

OPENING_M = 0.056              # 张开：开口宽度（米）——没有夹爪几何时的兜底值
                              # （真机上用 gripper.opening_mm 那句满开口，见 _opening_m）
# 合爪三段走：远段大步、接近接触后小步逼近、顶住之后照捏力加压。
# 捏力 = kp ×（实际开口 − 命令开口）（两指合计；顶住时指头不动，位置伺服的力就是
# 这个，kp 见 piper.xml 的夹爪执行器）。实测 0.34 N 抬不起方块、1.68 N 抬得起。
CLOSE_COARSE_OPENINGS_M = (0.044, 0.0425)      # 远段大步（接触宽度 ~40 mm 之上）
CLOSE_FINE_STEP_M = 0.0005                     # 接近接触后的小步，也是加压的步长
CLOSE_FINE_LIMIT_M = 0.010                     # 小步的终点（低于本部署所有物体，空夹时能合到 2 cm 以下）
CLOSE_EMPTY_OPENING_MM = 20.0                  # 判空只看最终开口：合到 2 cm 以下 = 指间是空的
CLOSE_BLOCKED_TOL_M = 0.00025                  # 开口没跟着命令走这么多 = 被顶住
CLOSE_STARTED_TOL_M = 0.010                    # 从张开位合进去这么多，才算"真的在合"
CLOSE_SQUEEZE_N = 2.5                          # 顶住之后加压到的捏力（牛顿，两指合计）
                                               # 1.2 → 2.5：原来的 1.2 压在**自己量的阈值
                                               # 之下**（注释里那句"0.34 N 抬不起、1.68 N
                                               # 抬得起"就是它自己的标定），实测一轮 `pinch_n`
                                               # 正好 1.197 N：抬起 127 mm 成功，回位途中滑掉。
                                               # 2.5 = 1.68 × 1.5，留一半余量。加压量按
                                               # 干涉量算 = 2.5/200 = 12.5 mm，远在夹爪
                                               # forcerange（±10 N）之内。
                                               # 上限受的不是力，是接触几何：指头没落到
                                               # 平行面上（骑在棱上），再大的力也只是把物体
                                               # 更快挤出去。
SQUEEZE_ROUNDS = 3                             # 加压最多重来几轮，每轮按**实测开口**重压
                                               # （见合爪那段的说明：接触可能先停在离物体
                                               # 几毫米的地方，一次压不到位）
GRIPPER_KP = 200.0                             # 夹爪位置伺服的刚度，与 piper.xml 一致
# 注：原来还有 GRABBED_MIN_FRACTION（"握着时开口该多宽"）和 BLOCK_AT_TIP_MM（方块离爪尖
# 多近算还在手里）——那两条都要**物体位姿源**，真机没有，判据改用 client.holding()。
DESCEND_MAX_JOINT_MOVE_DEG = 70.0
# 下爪那一步"算到位"的判据（米）。比全局的 SETTLED_M（2 mm）松，理由是实测踩过的：
# 从**实到的**悬停位（偏 5 mm/5°）解下爪，IK 只能收敛到差 2.3 mm；而判据是 2.0 mm，
# 于是**整个解被判废、一步不走**——现场就是"悬停到位了、下爪一动不动"。
# 差这 2.3 mm 换来的是什么：物体宽 74 mm、开口 102 mm、指板 72 mm，照样夹得住；
# 而且 move_tip 有两轮闭环、合爪那一步还有接触检测兜底。0.3 mm 换"完全不干"，不划算。
# 判据**不拍常数**，按爪和物体自己的尺寸现算：见 grasp.descend_settled_m()。
# 实测踩过：拍 2 mm → 差 2.3 mm 一步不走；拍 5 mm → 下一轮差 6.84 mm 还是不走。
# 差多少算"还能夹住"是物理决定的——(开口 − 物体宽)/2，跟这一轮量到的宽度走。
# 下爪那一步允许的关节移动上限。悬停与抓取两个姿态本就不同族（实测这一落要 41~48°）；
# 真换到腕部另一支上去要做 104° 起步的翻转（现场：J6 拧了 280°、指头撞上方块、爪尖
# 差 21.5 mm，合爪时开口压到 29.6 mm 把方块挤开）。两档之间空得很，70 正好落在中间。
# 悬停那一步**只**保一条判据：从这儿能一步下到抓取点（descends_from）。下面这三条是
# 位置/姿态精度，在悬停这儿冗余——下爪是按臂实到的关节角重新解 IK 的，悬停偏一点会被
# 它吃掉。放得比抓取那一步宽，是为了别让"路过"的姿势把整轮卡死。
HOVER_LATERAL_TOL_M = 0.030
HOVER_ALONG_TOL_M = 0.030
HOVER_CLOSING_TOL_DEG = 20.0
# 悬停这一步工具轴允许歪多少。**和抓取那一步的 `grasp.MAX_OBLIQUITY_DEG`（12°）分开**：
# 那个管的是"两指别斜着切进去"（抓握质量，会变成线接触、夹不稳），悬停只是路过，
# 歪一点不影响抓，而歪一点往往正好是"这个位置竖直够不着"的解药。
HOVER_OBLIQUITY_DEG = 35.0
HOVER_TOLERANCE_M = 0.018      # 悬停到位判据（18 mm）。悬停只是路过，下爪那一步按
                               # **实到**的关节角重新解 IK，偏几毫米会被吃掉。
                               # 5 → 18 mm 的现场依据（2026-11-19 16:00 那次）：命令
                               # [24.3,145.5,-144.4,-2.7,69.9,12.2]，实到
                               # [24.5,146.3,-144.0,-2.7,69.5,12.2]——关节只差 1.3°，
                               # 折算爪尖 12 mm，被 5 mm 闸判成「臂没跟指令走」整轮作废。
                               # 1.3° 是位置伺服没有积分项时的静摩擦稳态偏差（J2 力臂
                               # ~0.5 m → 1° ≈ 8.7 mm），多走几轮也收敛不下去。
# 注：环带、有效深度占比那些**视觉参数**（RING_* / MIN_FILLED_FRACTION）不在这儿了——
# 跟着算法进了视觉服务（service/perception/grasp_geometry）。本文件不该再有视觉的调参。


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# 下爪"停在半路"的判据**按方向拆成两条**（都能用环境变量改，现场调参不必改代码）。
# 为什么必须拆：实测（2026-11-30 11:24）爪尖竖直只差 2.5 mm（离面 14.9 mm、计划 11.2 mm，
# 这个高度照样能夹），但横向差 15.8 mm —— 3D 距离 16.0 mm 一头撞上单条 15 mm 闸，于是
# "走到底了却不合爪"。横向 16 mm 正是这条臂位置伺服的静摩擦稳态偏差量级（J2 力臂
# ~0.5 m，1° ≈ 8.7 mm），会**稳定复现**，不是偶发。物理上：开口 100 mm、物体 41.5 mm，
# 横向偏 16 mm 时两侧仍有 13 mm 余量，夹得住；真正危险的是**竖直**差得多（爪尖还悬在
# 物体上方很高 → 合爪夹空、或压在台面上）。
# 设成 0 或很大的数就等于"关掉这道闸"：ROBONIX_GRASP_DESCEND_ABORT_MM=999
DESCEND_ABORT_M = _env_float("ROBONIX_GRASP_DESCEND_ABORT_MM", 15.0) / 1000.0
DESCEND_LATERAL_ABORT_M = _env_float("ROBONIX_GRASP_DESCEND_LATERAL_MM", 25.0) / 1000.0
# 爪尖离承托面的硬下限（米）。下爪"算到位"的判据是按夹爪开口/物体宽度现算的
# （grasp.descend_settled_m，实测会放到 14 mm），比爪尖该留的间隙（7–11 mm）还宽，
# 而且只看距离范数、不看方向 —— 于是"向下偏 7.9 mm"会被判成可接受，指头压在台面上
# （11-27 09:55 实测：计划停在面上 10.6 mm，实到 1–2 mm）。低于这个下限就沿法向抬回去。
MIN_TIP_CLEARANCE_M = 0.005
# 抬回时瞄的高度（米）：比下限留 2 mm 余量，避免抬回去又掉到门限上。
CLEARANCE_BACKOFF_M = 0.007


# ---- 下爪最后一段（到达接近点就合爪） ----
# 粗段走到计划抓取点上方 CONTACT_COARSE_GAP_MM 的接近点就是终点：到达即合爪
# （见 motion.descend_to_approach）。关掉它（ROBONIX_GRASP_CONTACT_STOP=0）就退回
# "一次走到计划抓取点"，用来做 A/B 对照。
def _env_bool(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "off", "no")


# 环境变量名是历史遗留（原来叫"接触即停"）；现在它开关的是"停在接近点合爪"。
APPROACH_STOP_ENABLED = _env_bool("ROBONIX_GRASP_CONTACT_STOP", True)
CONTACT_COARSE_GAP_MM = float(os.environ.get("ROBONIX_GRASP_CONTACT_GAP_MM")
                              or motion.CONTACT_COARSE_GAP_M * 1000.0)
# 接触发生在离拟合面这么高（米）以上，就不是"贴到面上"，而是撞到了别的东西。
CONTACT_MAX_CLEARANCE_M = 0.030
# 合爪时"顶住"的开口比物体宽出这么多，只记一条"可疑"（多半是宽度估小了，或指头骑边）——
# 判空不靠它，只看最终开口（CLOSE_EMPTY_OPENING_MM）。实测：正常夹住在
# 42.6 mm（方块 40 mm，指垫 2.6 mm）；失败那轮停在 52.2 mm（宽 12.2 mm）。
CLOSE_CONTACT_MAX_GAP_MM = 5.0
# 下爪前夹爪必须真的张到满开：命令 102 mm，节点按 100 mm 行程限幅，回读约 99.4 mm，
# 所以允许比命令低 5 mm。半开（56 mm 兜底 / 51 mm 单位错误 / 被物体卡住）会让指头
# 在下爪时蹭到物体顶面——这是代码里记录过的现场故障。
GRIPPER_FULL_OPEN_TOL_M = 0.005


def ensure_gripper_open(client, target_m: float,
                        tolerance_m: float = GRIPPER_FULL_OPEN_TOL_M) -> dict:
    """下爪前确认夹爪真的张到满开；不满就补开一次，返回前后开口的现场。

    Args:
        client: 有 state()/gripper() 的客户端（真机、测试替身同一接口）。
        target_m: 满开口（米）。
        tolerance_m: 回读值允许比命令低多少（节点按行程限幅，实测低约 2.6 mm）。

    Returns:
        {"target_mm", "min_mm", "before_mm", "after_mm", "retried", "ok"}；
        补开出错时另有 "error"。第一次就不低于 min 时不发命令。
    """
    target = max(0.0, float(target_m))
    minimum = max(0.0, target - float(tolerance_m))
    before = float(client.state()["gripper_m"])
    record = {"target_mm": round(target * 1000, 1),
              "min_mm": round(minimum * 1000, 1),
              "before_mm": round(before * 1000, 1),
              "after_mm": None, "retried": False, "ok": before >= minimum}
    if record["ok"]:
        record["after_mm"] = record["before_mm"]
        return record
    log.warning("下爪前夹爪没张到满开：实际 %.1f mm（要求 ≥ %.1f mm），补开一次",
                before * 1000, minimum * 1000)
    try:
        after = float(client.gripper(target))
    except Exception as error:                     # noqa: BLE001 —— 由调用方如实上报
        record.update(retried=True, ok=False,
                      error="%s: %s" % (type(error).__name__, error))
        return record
    record.update(retried=True, after_mm=round(after * 1000, 1),
                  ok=after >= minimum)
    return record


# 抬起（走回悬停位）按关节角判到位：伺服自己的到位判据是 1.0°，留点余量给 1.5°。
LIFT_MAX_ANGLE_ERROR_DEG = 1.5
# 下爪差这么多（米）就判定"根本没到位"，**不再合爪**，整轮作废并如实报出来。
# 现场：爪尖比计划高了 21 mm（指头被方块顶住下不去），伺服每个动作顶满 30 秒超时、
# 三轮共 89 秒，然后照样合爪把开口压到 34.1 mm（方块 40 mm）——从方块边上挤过去，
# 把方块推走 26 mm，什么也没夹到。够不到就别夹，比"顶着挤"干净得多。
#
# 10 → 15 mm：原来那道闸正好压在伺服的误差地板上。关节 frictionloss=0.3、位置伺服
# 没有积分项（力 = kp×偏差），稳态偏差就是 0.3/kp —— J1~J3 是 0.215°、J4 0.43°、
# J5/J6 0.573°。这个场景的方块离基座 0.574 m（斜面在 world x=0.24、基座在 −0.335），
# **1° 正好就是 10.0 mm**：闸门与地板是同一条线，于是同一副姿态轮轮在 9~12 mm 之间
# 跳。实测连续几轮 9.0 / 10.2 / 10.2 / 10.3 / 10.8 / 11.6 mm——9.0 那轮夹起来了，
# 10.2 那轮报"被顶住"。而这个偏差是**静摩擦堵住**，不是没等够，等多久都还是这么多
# （爬升靠 move_tip 那第二刀，但它解出来的关节移动量 0.58° 和摩擦带同量级，顶不开就
# 又咬住，收不下去）。15 mm 落在"伺服地板（≤12）"与"真被顶住（21.5）"之间。
# 注意它只是把闸门挪到地板之上，地板本身没动：要真降下来得减小力臂（方块挪近基座），
# 或者降 frictionloss、提 J1~J3 的 kp。


def _hover_failure_why(error_mm: float, tol_mm: float,
                       commanded: list, actual: list) -> str:
    """悬停失败时给出**分得清**的原因：关节跟到了、只是爪尖差几毫米 ≠ 示教模式。"""
    joint_gap = 0.0
    if commanded and actual and len(commanded) == len(actual):
        joint_gap = max(abs(float(a) - float(b)) for a, b in zip(commanded, actual))
    head = ("悬停没走到位：爪尖差 %.0f mm（判据 %.0f mm）。命令 %s，实到 %s。"
            % (error_mm, tol_mm, commanded, actual))
    if joint_gap <= 2.5:
        return (head + " 关节其实跟到了（最大差 %.1f°），差的是位置伺服的静摩擦稳态偏差"
                "——臂被挡住了、或者这个姿态在这一段负载下就是差这几毫米。"
                "（不是示教模式/未使能：那两种会整条臂不动，差几十度。）" % joint_gap)
    return (head + " 关节最大差 %.1f°——臂基本没跟指令走，多半是示教模式/未使能/急停/"
            "关节被挡，先 arm/status 看 ctrl_mode/teach/err。" % joint_gap)


class Pipeline:
    """一条抓取流程。走位回调（servo）由外面注入；"看"那一步打给视觉服务。"""

    def __init__(self, client, calib, servo, scene: dict, out_dir: Path,
                 vision=None, observe_scan_config: dict | None = None,
                 look_gate_config: dict | None = None,
                 look_batch_config: dict | None = None,
                 home_joints_deg=None,
                 reuse_look_config: dict | None = None):
        self.client = client
        self.calib = calib
        # 视觉客户端（grasp_skill.vision_service.VisionClient）。"看"那一步（取帧、
        # 检测、平面、顶面、框→三维）全在视觉服务里，这里只负责调它、搬坐标系。
        self.vision = vision
        # 多观察位扫描的覆盖项（部署清单的 observe_scan 块）。**这里不合并默认值**——
        # 合并发生在规划那一步（observe_scan.merged_config），好处是清单里只写要改的那几个键，
        # 而且"哪些键有默认值"只有插件那一处定义。
        self.observe_scan_config = dict(observe_scan_config or {})
        # 几何预筛（部署清单的 look_gate 块）。默认值在 grasp_skill/look_gate.py 里合并，
        # 这里只收原样；模块不在（旧包）就当没有这一层。
        self.look_gate_config = dict(look_gate_config or {})
        # 批量观察（部署清单的 look_batch 块）：把候选观察位一排拍完（只钉帧、不调 VLM），
        # 最后**一张请求**带 N 张图问大模型"哪张最清楚"，再按被选中那帧的相机位姿换算。
        # 关掉/服务端不支持/拍失败时自动退回「一眼一调」的老路径（见 _observe_batch）。
        self.look_batch_config = dict(look_batch_config or {})
        # 「observe 刚量过、pick 就别再找一遍」：pilot 有时会先单独调 observe 再调 pick，
        # 两步都把"走到观察位 + 拍一张 + 问 VLM"走一遍，白花 20–40 s。这里把 observe 的
        # 测量缓存下来，pick 在同样的目标、臂没挪窝、且没过期时直接复用。
        self.reuse_look_config = dict(reuse_look_config or {})
        self._look_cache: dict | None = None
        # 退避重试时的"少拍几张"：记住上一轮在哪个观察位看准过，第 2 轮起只拍它 + 一个候选。
        # VLM 一次请求的耗时几乎随张数线性涨（实测 4 张 45–58 s），少一半就省 20–30 s。
        self._attempt_no = 0
        self._last_batch_pick: dict | None = None
        # 抓完回位到哪个姿态：必须和底盘 arm-home guard、piper_ctl.home 用同一个
        # 目标（清单 `home_joints_deg`）。默认全零；坏值退回全零并告警。
        self.home_joints_deg = [0.0] * 6
        try:
            _home = [float(v) for v in (home_joints_deg or [])]
        except (TypeError, ValueError):
            _home = []
        if len(_home) == 6:
            self.home_joints_deg = _home
        elif _home:
            log.warning("home_joints_deg 不是 6 个数，抓取回位改用全零：%r", _home)
        if look_gate is None:
            self.gate = None
        else:
            self.gate = look_gate.ViewGate(calib, self.look_gate_config)
        # 阶段计时：_mark_stage 是流水线里确定的阶段边界（1-hover / 2-detect /
        # 3-descend / 4-closed / 5-lift），在那里打点，相邻两点的时间差就是这个
        # 阶段花了多久。想知道"一轮的时间去哪了"看这个，别看函数级的 profiler——
        # 那个只知道"16 秒花在等 ROS 回调上"，不知道是哪个阶段在等。
        self._t0: float | None = None
        self._timings: list = []
        self._capture = {}
        self._run_started = None
        self.servo = servo                    # move(joints_deg) -> 实际关节角（度）
        self.scene = scene                    # real_adapter.scene_from_config 的产物
        # out_dir 给 None 就整轮不落盘（技能默认不落；开发台上照旧落）
        self.out_dir = None if out_dir is None else Path(out_dir)
        self.to_base = np.linalg.inv(getattr(calib, "base_pose", np.eye(4)))
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def observe(self) -> dict:
        """回拍照位看一眼、只量不动：走到固定姿势、张开夹爪、量一眼并给出计划结论。

        臂只走"回观察位"这一步（外加张开夹爪），**不做任何抓取动作**。量的是这一眼的
        检测框、顶面中心、承托面的朝向、闭合方向、投影宽度，以及照这些量算出来的计划
        过不过关——给抓之前确认现场、或者抓失败后查原因用。
        """
        self._t0 = time.monotonic()
        self._run_started = time.time()
        self._run_dir = None
        achieved = self.servo(self._photo_pose())
        self.client.gripper(self._opening_m())
        self._mark_stage("photo")
        joints = [round(float(v), 2) for v in achieved]
        result = {"ok": False, "action": "observe",
                  "environment": self.scene.get("environment"),
                  "problems": [],
                  "stages": {"photo": {"joints_deg": joints,
                                       "look_joints_deg": joints}}}
        dry_look = self._dry_run_look()
        if dry_look is not None:
            # 演练模式：桌上本来就没有东西，"看一眼"必然失败。这里直接交一份虚拟测量，
            # 让 pilot 能一路走到 pick，把整条动作链演示完整。
            look = dry_look
            result["dry_run"] = True
            log.warning("dry-run 演练：observe 跳过找物体，直接回虚拟测量 top=%s",
                        [round(float(v), 4) for v in look["top_point"]])
        else:
            look = self._look("photo")
        result["stages"]["look_photo"] = look.get("report")
        result["stages"]["look"] = self._look_record(look)
        if not look["ok"]:
            result["problems"].append("在拍照位没看准：" + look["why"])
            self._write_run_artifacts(result)
            return result
        # 缓存这一份测量：紧接着的 pick 若目标和臂位都没变，直接用它（见 _take_cached_look）。
        self._look_cache = {"look": look, "mono": time.monotonic(),
                            "joints": list(joints), "target": self._target_name()}
        result["measurement"] = {
            "top_point_m": np.round(np.asarray(look["top_point"], dtype=float), 4).tolist(),
            "support": {
                "point_m": np.round(np.asarray(look["plane"]["point"], dtype=float), 4).tolist(),
                "normal": np.round(np.asarray(look["plane"]["normal"], dtype=float), 4).tolist(),
            },
            "long_axis": np.round(np.asarray(look["long_axis"], dtype=float), 4).tolist(),
            "closing": np.round(np.asarray(look["closing"], dtype=float), 4).tolist(),
            "footprint_width_m": look.get("footprint_width"),
            "request_id": look.get("request_id"),
        }
        if getattr(self.calib, "gripper", None) is None:
            result["problems"].append("计划没通过：这份标定里没有夹爪尺寸（gripper_size）")
            self._write_run_artifacts(result)
            return result
        plan = grasp.plan(look["top_point"], look["plane"], look["long_axis"],
                          look["closing"], look["footprint_width"], self.calib.gripper)
        result["stages"]["plan"] = {
            "object_height_mm": plan["object_height_m"] * 1000,
            "tip_height_mm": (None if plan["tip_height_m"] is None
                              else plan["tip_height_m"] * 1000),
            "hover_tip_m": np.round(plan["hover_tip"], 4).tolist(),
            "grasp_tip_m": (None if plan["grasp_tip"] is None
                            else np.round(plan["grasp_tip"], 4).tolist()),
            "footprint_width_mm": (None if plan.get("footprint_width_m") is None
                                   else plan["footprint_width_m"] * 1000),
            "problems": list(plan["problems"]),
        }
        if not plan["ok"]:
            result["problems"].append("计划没通过：" + "；".join(plan["problems"]))
            self._write_run_artifacts(result)
            return result
        result["ok"] = True
        self._write_run_artifacts(result)
        return result

    def _target_name(self) -> str:
        """目标名字，给视觉服务当检测的提示词。

        scene 里那份是 `object_<名字>`（real_adapter 拼的），
        这里去掉前缀——提示词里要的是人能看懂的名字。
        """
        return str(self.scene["target"]["name"]).removeprefix("object_")

    def _opening_m(self) -> float:
        """张开到多大：有夹爪几何就用**满开口**，没有才退回常量。

        真机上 56 mm 这个兜底值对稍大一点的物体就是"没张开"——指头会蹭着物体下去
        （实测：下爪时夹爪没张到最大）。满开口是标定台「夹爪」页量的那个数。
        """
        full = (self.calib.gripper or {}).get("opening_mm") if getattr(self.calib, "gripper", None) else None
        return max(OPENING_M, float(full) / 1000.0) if full else OPENING_M

    def opening_m(self) -> float:
        """张开到多大（米）：有夹爪几何用满开口，没有就退常量。

        `put_down` 也要用它（"开到最大"必须和抓取那套同一个口径），所以给它一个
        公开入口，不在编排层重复算。
        """
        return self._opening_m()

    def _photo_pose(self) -> list:
        """拍照位：**固定姿势**——不解 IK、不看物体在哪、不留任何东西给后面的步骤。

        真机那份是标定时教好的（artifacts/poses/observe_pose.json，与部署清单的
        roboarm_ik.init_joints_deg 同源）。仿真那边有它自己的一份（写在 tools/grasp_tilt
        的 sim_ik 里）：两边相机装法一致，但场景坐标不同，所以各教各的。
        """
        joints = getattr(self.calib, "observe_joints", None)
        if joints is None:
            raise RuntimeError("这份标定里没有拍照位（observe_joints）")
        return [float(v) for v in joints]

    def _look(self, label: str) -> dict:
        """让视觉服务量一次：回这一眼看到的（框、顶面、承托面、朝向、投影宽度）。

        量的活全在服务里（`service/perception/grasp_geometry`）：它自己订阅相机、取
        最新一帧、跑检测与几何，把**相机系**结果交回来。本方法只把结果搬到基座系——
        **本文件里一行像素都不碰**。

        每一次"看"都是一次独立测量，不读上一步留下的任何量。失败不抛异常，
        回 {"ok": False, "why": ...}，由调用方写进 problems。
        """
        # 量之前确认夹爪是张开的：手指挡在物体前面，这一眼就白量了。已经张着就不动它
        # ——再发一次命令要等"动过之后停住"，指头本来就在位，得白等一次超时。
        if self.client.state()["gripper_m"] < self._opening_m() - GRIPPER_FULL_OPEN_TOL_M:
            self.client.gripper(self._opening_m())
        state = self.client.state()
        camera_base = state["camera_pose"]
        # 留下这一次的现场：`state` 里含相机位姿（相机系→基座系要用的那一乘）。
        # 原始帧不在这儿——帧在视觉服务那边，技能端不订阅相机。
        self._capture = {"state": json.loads(json.dumps(state, default=_json_default))}
        if self.vision is None:
            why = "视觉客户端没接上（技能没有走 on_activate 建 VisionClient）"
            self._capture["why"] = why
            return {"ok": False, "why": why, "kind": "server", "retryable": False}
        try:
            measured = self.vision.locate(target=self._target_name())
        except vision_service.VisionError as error:
            # 服务连不上、或者这一眼量不出来：**如实报，不退回默认值**。拿旧值或默认值
            # 往下走，就是"看起来像算法坏了"的来源（这一条踩过）。
            # retryable 告诉调用方"换个观察位有没有意义"：只有"这一眼没量出来"值得换；
            # 连不上/服务报错/传参错误换多少角度都一样（见 retryable_measurement_failure）。
            self._capture["why"] = str(error)
            return {"ok": False, "why": str(error), "kind": getattr(error, "kind", None),
                    "retryable": retryable_measurement_failure(error)}

        return self._observation_from_measured(measured, camera_base, label)

    # ------------------------------------------------------------ 演练模式
    def _reuse_config(self) -> dict:
        cfg = self.reuse_look_config
        try:
            max_age = float(cfg.get("max_age_s", 45.0))
        except (TypeError, ValueError):
            max_age = 45.0
        try:
            max_delta = float(cfg.get("max_joint_delta_deg", 4.0))
        except (TypeError, ValueError):
            max_delta = 4.0
        return {"enabled": bool(cfg.get("enabled", True)),
                "max_age_s": max(0.0, max_age),
                "max_joint_delta_deg": max(0.0, max_delta)}

    def _take_cached_look(self):
        """把上一次 observe 的测量交给这次的 pick（用掉就清空）。

        复用条件（任一不满足就返回 None，照常重新找）：
          - 缓存还在、且是**同一个目标**（`scene["target"]["name"]` 相同）；
          - 没过期（`reuse_look.enabled` / `max_age_s`）；
          - 臂没挪窝（当前关节角与 observe 那一帧比，最大差 ≤ `max_joint_delta_deg`）。
        臂挪了就不复用了：测量点是在那一帧的相机位姿下换算到基座系的。
        """
        cache = self._look_cache
        if not cache:
            return None
        cfg = self._reuse_config()
        if not cfg["enabled"]:
            return None
        if str(cache.get("target") or "") != str(self._target_name() or ""):
            log.info("不复用观察结果：目标变了（%r → %r）",
                     cache.get("target"), self._target_name())
            return None
        age = time.monotonic() - float(cache.get("mono") or 0.0)
        if age > cfg["max_age_s"]:
            log.info("不复用观察结果：已经过了 %.0f s（上限 %.0f s）", age, cfg["max_age_s"])
            return None
        try:
            now = [float(v) for v in self.client.state()["joints_deg"]]
        except Exception:                            # noqa: BLE001 —— 拿不到就不复用
            return None
        joints = cache.get("joints") or []
        if len(now) >= 6 and len(joints) >= 6:
            delta = max(abs(a - float(b)) for a, b in zip(now[:6], joints[:6]))
            if delta > cfg["max_joint_delta_deg"]:
                log.info("不复用观察结果：臂已挪动 %.1f°（上限 %.1f°）",
                         delta, cfg["max_joint_delta_deg"])
                return None
        self._look_cache = None
        return cache["look"], age, joints

    def _dry_run_look(self):
        """演练模式：没物体也造一条"量到了"的观察结论。关着时返回 None。

        开关走部署环境变量（`start.sh` 会把清单 `env:` 里的一切 export 给 provider）：
          ROBONIX_GRASP_DRY_RUN          空/0 = 关；1 = 用默认点；"x,y,z" = 指定基座系顶面点
          ROBONIX_GRASP_DRY_RUN_SURFACE  承托面 z（米，缺省 = 顶面 z − 物体高）
          ROBONIX_GRASP_DRY_RUN_SIZE     物体尺寸 mm（"长,宽,高"，缺省 40,40,30）
        顶面点缺省 [0.42, 0.0, 承托面 + 0.03]，即"正前方 42 cm、桌面上一块 40×40×30 的方块"。
        """
        raw = (os.environ.get("ROBONIX_GRASP_DRY_RUN") or "").strip()
        if raw in ("", "0", "false", "False", "off"):
            return None

        def _floats(text, count, default):
            try:
                values = [float(part) for part in str(text).replace(";", ",").split(",")]
            except (TypeError, ValueError):
                return list(default)
            return values if len(values) == count else list(default)

        size = _floats(os.environ.get("ROBONIX_GRASP_DRY_RUN_SIZE"), 3, (40.0, 40.0, 30.0))
        height_m = max(0.005, size[2] / 1000.0)
        surface_given = _floats(os.environ.get("ROBONIX_GRASP_DRY_RUN_SURFACE"), 1, (None,))
        if raw in ("1", "true", "True", "on"):
            point = None
        else:
            point = _floats(raw, 3, (0.42, 0.0, 0.0))
        if surface_given[0] is None:
            surface_z = (point[2] - height_m) if point else -0.0657
        else:
            surface_z = float(surface_given[0])
        if not point:
            point = [0.42, 0.0, surface_z + height_m]
        state = self.client.state()
        try:
            camera_base = self.calib.camera(state["joints_deg"])
        except Exception:                                # noqa: BLE001 —— 只为记录一致性
            camera_base = np.eye(4)
        return {
            "ok": True,
            "obb": {"bbox": [0.0, 0.0, 0.0, 0.0], "center_px": (0.5, 0.5)},
            "top_point": np.asarray([float(v) for v in point], dtype=float),
            "plane": {"point": np.asarray([float(point[0]), float(point[1]), surface_z],
                                          dtype=float),
                      "normal": np.asarray([0.0, 0.0, 1.0])},
            "long_axis": np.asarray([1.0, 0.0, 0.0]),
            "closing": np.asarray([0.0, 1.0, 0.0]),
            "footprint_width": max(0.005, size[1] / 1000.0),
            "camera_base": camera_base,
            "report": {"dry_run": True},
            "request_id": "dry-run",
        }

    def _observation_from_measured(self, measured: dict, camera_base, label: str) -> dict:
        """把服务量回来的**相机系**结果搬成基座系的一条观察结论。

        `_look`（一眼一调）和批量模式（`_observe_batch`：拍完 N 张再问一次）共用这一段。
        关键：`camera_base` 必须是**拍这一帧时**的相机位姿——批量模式里臂已经离开那一站了，
        用当前位姿去换算会把结果整体挪几十厘米。
        """
        rotation = np.asarray(camera_base, dtype=float)[:3, :3]
        top_point = to_base(camera_base, measured["top_point"])
        plane_point = to_base(camera_base, measured["support"]["point"])
        normal = rotation @ np.asarray(measured["support"]["normal"], dtype=float)
        normal = normal / np.linalg.norm(normal)
        long_axis = rotation @ np.asarray(measured["long_axis"], dtype=float)
        long_axis = long_axis / np.linalg.norm(long_axis)
        closing = rotation @ np.asarray(measured["closing"], dtype=float)
        closing = closing / np.linalg.norm(closing)

        bbox = [float(v) for v in measured["bbox"]]
        diagnostics = measured.get("diagnostics") or {}
        self._capture["detector"] = diagnostics
        # 这一眼服务给了承托面：记下高度，观察位扫描拿它当先验（见 _estimate_surface_z_from_capture）。
        self._capture["surface_z_m"] = float(plane_point[2])
        self._mark_stage(label)
        return {
            "ok": True,
            "obb": {"bbox": bbox,
                    "center_px": ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)},
            "top_point": np.asarray(top_point, dtype=float),
            "plane": {"point": np.asarray(plane_point, dtype=float), "normal": normal},
            "long_axis": np.asarray(long_axis, dtype=float),
            "closing": np.asarray(closing, dtype=float),
            "footprint_width": measured.get("footprint_width"),
            "camera_base": camera_base,
            "report": diagnostics,
            "request_id": measured.get("request_id"),
        }

    # ------------------------------------------------------------ 几何预筛
    def _gate_screen(self, joints_deg, surface_z, dedupe: bool = True):
        """这一眼值不值得走：None = 没装/算不出来（照常看）。"""
        if self.gate is None:
            return None
        try:
            return self.gate.screen(joints_deg, surface_z, dedupe=dedupe)
        except Exception as error:                   # noqa: BLE001 —— fail-open
            log.warning("几何预筛出错（%s: %s），这一眼照常看", type(error).__name__, error)
            return None

    def _gate_mark(self, joints_deg, surface_z) -> None:
        """记下这个视角看过的桌面（供后面去重）。"""
        if self.gate is None:
            return
        try:
            self.gate.mark(joints_deg, surface_z)
        except Exception:                            # noqa: BLE001
            pass

    @staticmethod
    def _pose_seen(joints_deg, seen_poses) -> bool:
        """这个位姿是不是已经走过/看过了：每个关节都差不到 `_ANCHOR_SAME_DEG` 度就算。

        多锚点时用得上：锚点可能就写成标称位、某个锚点周围的扫描位也可能跟前面撞上。
        重复走一遍既费时间又没有任何新信息。
        """
        return any(len(tried) == len(joints_deg)
                   and max(abs(float(a) - float(b)) for a, b in zip(joints_deg, tried))
                   <= _ANCHOR_SAME_DEG
                   for tried in seen_poses)

    def _estimate_surface_z_from_capture(self, config) -> float | None:
        """估一个"支撑面高度"（基座系 z，米），给多观察位扫描当先验；估不出返回 None。

        来源优先级：
          1. 视觉结果里服务给的承托面（`_look` 成功时记下的 `surface_z_m`）；
          2. 兼容离线/测试注入的原始深度帧（真实运行里本技能**不订阅相机**，走不到）；
          3. None —— 调用方退回 scene 里那个常量承托面（按 table_height_m 拼的）。

        真实运行里第 1 条帮不上忙：扫描只在"这一眼没量出来"时触发，而那一眼服务不返回
        承托面（失败响应只有 message + result_json={ok:false, why}）。所以真机上这一层
        目前实际会退到配置常量——见 CAPABILITY.md / README 的已知限制与 TODO。
        """
        surface_z = self._capture.get("surface_z_m")
        if surface_z is not None:
            try:
                return float(surface_z)
            except (TypeError, ValueError):
                pass
        depth = self._capture.get("depth")
        capture_state = self._capture.get("state") or {}
        camera_pose = capture_state.get("camera_pose")
        camera_matrix = getattr(self.calib, "camera_matrix", None)
        if depth is None or camera_pose is None or camera_matrix is None:
            return None
        if observe_scan is None:
            return None
        try:
            value = observe_scan.estimate_surface_z(
                depth, np.asarray(camera_pose, dtype=float),
                np.asarray(camera_matrix, dtype=float), config)
        except Exception as error:                # noqa: BLE001 —— 估不出由调用方退回去
            log.warning("估支撑面高度出错（%s: %s）", type(error).__name__, error)
            return None
        return None if value is None else float(value)

    # ------------------------------------------------------------ 批量观察
    def _batch_config(self) -> dict:
        """归一化 look_batch 配置（坏值回默认、永不抛异常）。"""
        cfg = {"enabled": True, "max_images": 6,
               "reaim_enabled": True, "reaim_deg": 8.0}
        raw = self.look_batch_config
        if not isinstance(raw, dict):
            return cfg
        enabled = raw.get("enabled", True)
        if isinstance(enabled, bool):
            cfg["enabled"] = enabled
        max_images = raw.get("max_images", 6)
        if isinstance(max_images, int) and not isinstance(max_images, bool) and max_images > 0:
            cfg["max_images"] = min(int(max_images), 8)     # 服务端硬上限 8
        reaim_enabled = raw.get("reaim_enabled", True)
        if isinstance(reaim_enabled, bool):
            cfg["reaim_enabled"] = reaim_enabled
        reaim_deg = raw.get("reaim_deg", 8.0)
        if isinstance(reaim_deg, (int, float)) and not isinstance(reaim_deg, bool):
            deg = float(reaim_deg)
            if np.isfinite(deg) and deg > 0.0:
                cfg["reaim_deg"] = float(min(max(deg, 2.0), 30.0))
        return cfg

    def _batch_poses(self) -> list:
        """批量模式要拍的候选位姿：标称位 + 清单里人示教/指定的锚点。

        **只拍锚点，不拍自动规划位**：规划位需要"支撑面高度"先验，而那个先验来自一次
        成功测量；批量模式在问模型之前根本没有测量结果，硬拿配置里的老高度去规划，会把
        后面的位姿全打到错误的高度上（这份清单的 table_height_m 实测比现场低 0.39 m）。
        """
        poses = [("标称位", [float(v) for v in self._photo_pose()])]
        anchors = []
        if observe_scan is not None:
            try:
                anchors = list(observe_scan.merged_config(
                    self.observe_scan_config).get("anchors_deg") or [])
            except Exception as error:               # noqa: BLE001 —— 配置坏了就只拍标称位
                log.warning("批量观察：observe_scan 配置不合法（%s: %s），只拍标称位",
                            type(error).__name__, error)
                anchors = []
        else:
            try:
                anchors = list(self.observe_scan_config.get("anchors_deg") or [])
            except Exception:                        # noqa: BLE001
                anchors = []
        seen = [poses[0][1]]
        for order, joints in enumerate(anchors, start=1):
            try:
                joints = [float(v) for v in joints]
            except (TypeError, ValueError):
                continue
            if len(joints) != 6 or not all(np.isfinite(joints)):
                continue
            if self._pose_seen(joints, seen):
                continue
            seen.append(joints)
            poses.append(("锚点 %d" % order, joints))
        return self._sort_poses_by_height(poses)

    def _camera_height_m(self, joints_deg):
        """该位姿下腕上相机在基座系里的高度（z）。算不出来返回 None。"""
        try:
            camera = self.calib.camera([float(v) for v in joints_deg])
            z = float(np.asarray(camera, dtype=float)[2, 3])
            return z if np.isfinite(z) else None
        except Exception:                            # noqa: BLE001 —— 排序失手不该拖垮观察
            return None

    def _sort_poses_by_height(self, poses: list) -> list:
        """按相机高度从低到高排（现场要求：先看最低的 home 位，再依次往上）。

        为什么按**相机高度**而不是关节角：这四个姿势都是俯视拍桌面，机身趴着时
        相机的 z 直接决定"能看见多远的桌沿/多低的物体",由低到高扫一遍遮挡最少。
        高度算不出来的位姿排在最后（保持原有相对顺序），不影响其它位的次序。
        """
        if len(poses) <= 1:
            return poses
        try:
            enabled = bool(self.look_batch_config.get("order_by_height", True))
        except Exception:                            # noqa: BLE001
            enabled = True
        if not enabled:
            return poses
        heights = []
        for index, (name, joints) in enumerate(poses):
            heights.append((self._camera_height_m(joints), index))
        if any(z is None for z, _ in heights):
            # 有一个算不出来就整套保持原序：只把"算不出来的那个"挪到末尾会让顺序
            # 变得既有高度因素又有失败因素，人看日志时反而难判断（标定缺失时尤其如此）。
            log.warning("批量观察：有 %d 个位姿算不出相机高度，跳过按高度排序",
                        sum(1 for z, _ in heights if z is None))
            return poses
        ordered = sorted(heights, key=lambda item: (item[0], item[1]))
        log.info("批量观察顺序（相机高度从低到高）：%s",
                 " → ".join("%s(%.3f m)" % (poses[i][0], z) if z is not None else poses[i][0]
                            for z, i in ordered))
        return [poses[i] for _, i in ordered]

    def _observe_batch(self, result: dict):
        """拍完一排观察位，再**一次请求**把 N 张图发给大模型，让它挑最清楚的那张。

        流程：逐个 `servo` 到候选位姿 → 每站做一次夹爪开合快拍 `_fused_sweep()`（多帧
        留到服务端融合；不花 token）→ 最后 `vision.locate_batch()` 带每站一张代表图问
        一次（`fuse_groups` 把每站的帧组分给服务端）→ 选中第 i 张 → 用**第 i 张拍下时**
        的相机位姿把结果换算到基座系（臂已经离开那一站了，不能用当前位置换算）。

        Returns:
            (look, info)：命中，look 是搬进基座系的结论、info 是给 stage 的记录；
            (None, None)：没开 / 服务端不支持 / 拍失败 / 一张都没看清 —— 调用方回退
            一眼一调的老路径（回退代价只是多走一趟标称位）。
        """
        cfg = self._batch_config()
        if not cfg["enabled"]:
            return None, None
        if self.vision is None or not hasattr(self.vision, "capture"):
            return None, None
        try:
            poses = self._batch_poses()
        except Exception as error:                   # noqa: BLE001 —— 拍照位都取不到就没戏
            log.warning("批量观察：取候选位姿出错（%s: %s），回退一眼一调",
                        type(error).__name__, error)
            return None, None
        fav = self._last_batch_pick
        if self._attempt_no > 1 and fav and fav.get("name"):
            first = [p for p in poses if p[0] == fav["name"]][:1]
            rest = [p for p in poses if p[0] != fav["name"]][:1]
            poses = first + rest
            log.info("批量观察（第 %d 轮）：上一轮在「%s」看准过，这轮只拍 %d 张",
                     self._attempt_no, fav["name"], len(poses))
        if len(poses) < 2:
            return None, None        # 只有标称位一个时批量省不了 token，也没意义

        started = time.monotonic()
        shots = []
        for index, (name, joints) in enumerate(poses):
            group = []
            try:
                self.servo(joints)
                if index == 0:
                    # 第一站就张爪：批量路径跳过了"先去标称位开爪"，指头挡镜头就白拍
                    self.client.gripper(self._opening_m())
                state = self.client.state()
                if self._fused_sweep_available():
                    # 每个机位都做一次夹爪开合融合快拍（臂不动）：同一机位多帧，
                    # 指头挡住的地方由别的帧补回来；第一帧是满开时拍的，当这一站的代表帧。
                    sweep = self._fused_sweep(label=name)
                    group = list(sweep["snapshot_ids"])
                    captured = sweep["captures"][0] if sweep["captures"] else group[0]
                else:
                    captured = self.vision.capture(label=name)
            except vision_service.VisionError as error:
                log.warning("批量观察：拍「%s」失败（%s），回退一眼一调", name, error)
                return None, None
            except Exception as error:               # noqa: BLE001 —— 伺服/状态话题失败
                log.warning("批量观察：走到「%s」失败（%s: %s），回退一眼一调",
                            name, type(error).__name__, error)
                return None, None
            # 新版 capture 回现场 dict（帧号/时间）；旧实现/测试替身回 snapshot_id 字符串。
            if isinstance(captured, dict):
                snapshot_id = str(captured.get("snapshot_id") or "")
                frame_id = str(captured.get("frame_id") or "")
                captured_at = captured.get("captured_at")
            else:
                snapshot_id = str(captured or "")
                frame_id = ""
                captured_at = None
            shots.append({"name": name,
                          "joints_deg": [float(v) for v in state["joints_deg"]],
                          "camera_base": np.asarray(state["camera_pose"], dtype=float),
                          "snapshot_id": snapshot_id,
                          "frame_id": frame_id,
                          "captured_at": captured_at,
                          "capture_mono": round(time.monotonic(), 3),
                          "group": group or [snapshot_id],
                          "state": _state_snapshot(state)})

        batch_kwargs = {}
        if any(len(s["group"]) > 1 for s in shots):
            # 每个机位一组帧，服务按被选中的那一组做融合（不同机位的深度不能混着取中值）。
            batch_kwargs["fuse_groups"] = [s["group"] for s in shots]
        try:
            measured = self.vision.locate_batch(
                target=self._target_name(),
                snapshot_ids=[s["snapshot_id"] for s in shots],
                max_images=min(cfg["max_images"], len(shots)),
                **batch_kwargs)
        except vision_service.VisionError as error:
            log.warning("批量观察：%d 张一起问也没量出来（%s），回退一眼一调",
                        len(shots), error)
            retry = self._reaim_after_clipped(shots, str(error), result)
            if retry[0] is not None:
                return retry
            return None, None

        batch = measured.get("_batch") if isinstance(measured, dict) else None
        batch = batch if isinstance(batch, dict) else {}
        try:
            index = int(batch.get("best_index", -1))
        except (TypeError, ValueError):
            index = -1
        if not 0 <= index < len(shots):
            index = 0
        chosen = shots[index]
        self._capture = {"state": {"joints_deg": chosen["joints_deg"],
                                   "camera_pose": chosen["camera_base"].tolist(),
                                   "batch_index": index}}
        look = self._observation_from_measured(
            measured, chosen["camera_base"], "2-look-batch")
        elapsed = time.monotonic() - started
        batch_shots = []
        for shot in shots:
            state = shot.get("state") or {}
            batch_shots.append({
                "name": shot["name"],
                "joints_deg": [round(float(v), 2) for v in shot["joints_deg"]],
                "camera_base": np.round(shot["camera_base"], 6).tolist(),
                "camera_height_m": round(float(shot["camera_base"][2, 3]), 4),
                "snapshot_id": shot["snapshot_id"],
                "group": list(shot["group"]),
                "frame_id": shot["frame_id"],
                "captured_at": shot["captured_at"],
                "capture_mono": shot["capture_mono"],
                "joints_stamp": state.get("joints_stamp"),
                "joints_age_s": state.get("joints_age_s"),
                "end_pose_age_s": state.get("end_pose_age_s"),
                "stale_sources": state.get("stale_sources"),
                "gripper_m": state.get("gripper_m"),
                "state": state,
            })
        look["batch"] = {"pose": chosen["name"], "index": index,
                         "tried": len(shots),
                         "names": [s["name"] for s in shots],
                         "joints_deg": [round(float(v), 2) for v in chosen["joints_deg"]],
                         "elapsed_s": round(elapsed, 3),
                         "batch_dir": (measured.get("batch_dir")
                                       if isinstance(measured, dict) else None),
                         "detector_batch": (measured.get("batch")
                                            if isinstance(measured, dict) else None),
                         "shots": batch_shots}
        self._last_batch_pick = {"name": chosen["name"],
                                 "joints_deg": list(chosen["joints_deg"])}
        result["stages"]["look_batch"] = dict(look["batch"])
        log.info("批量观察：拍了 %d 个机位（%s，每站 %d 帧）→ 一次请求，选中「%s」，用时 %.1f s",
                 len(shots), "、".join(s["name"] for s in shots),
                 len(chosen["group"]), chosen["name"], elapsed)
        return look, look["batch"]

    def _reaim_after_clipped(self, shots: list, message: str, result: dict) -> tuple:
        """批量观察全失败后，就地改一下取景再单帧问一次（最多两个方向）。

        「框贴到画面边上了」是这套系统最常见的失败：物体在画面边缘，VLM 不愿意给框。
        整轮回退一眼一调要把每个锚点再走一遍（几十秒），而换个俯仰角重拍一张往往就成了。
        做法：拿第一站（标称位）的关节角，J2 先减 `reaim_deg`（压低视线，把远处的东西
        拉进画面中央），不行再反向加一次；每次只 `capture` 一帧、只问单帧 `locate`。
        成功就用**那一站**实际相机位姿换算到基座系；两次都不成就回原来的回退路径。

        Returns:
            (look, info) 或 (None, None)
        """
        cfg = self._batch_config()
        if not cfg["reaim_enabled"] or not shots:
            return None, None
        base = shots[0]
        base_joints = [float(v) for v in base["joints_deg"]]
        # 方向优先由几何决定：抓取带偏在画面上半还是下半，算一次 ΔJ2 就知道该压还是该抬。
        # 算不出来（没开预筛/标定不全/带子不可见）才退回固定 ∓reaim_deg 试两个方向。
        deltas = []
        suggestion = None
        if self.gate is not None:
            guess = self._surface_z_guess()
            if guess is not None:
                try:
                    suggestion = self.gate.reaim_delta(base_joints, guess)
                except Exception as error:                # noqa: BLE001 —— 预筛不拦流程
                    log.warning("批量观察：算改取景角度失败（%s: %s），用固定角度",
                                type(error).__name__, error)
        if suggestion and abs(float(suggestion["delta_j2_deg"])) >= 1.0:
            deltas.append(float(suggestion["delta_j2_deg"]))
        for sign in (-1.0, 1.0):
            extra = float(sign * cfg["reaim_deg"])
            if all(abs(extra - d) > 0.5 for d in deltas):
                deltas.append(extra)
        deltas = deltas[:2]
        result.setdefault("stages", {})["look_reaim_plan"] = {
            "from": base["name"], "deltas_deg": [round(d, 2) for d in deltas],
            "gate_suggestion": suggestion}
        attempts = []
        for delta in deltas:
            joints = list(base_joints)
            joints[1] = float(min(max(joints[1] + delta, 0.0), 180.0))
            if abs(joints[1] - base_joints[1]) < 1e-6:       # 顶到关节限位，没得改
                continue
            sign = 1.0 if delta >= 0 else -1.0
            label = "2-look-reaim%+.1f" % round(joints[1] - base_joints[1], 1)
            if abs(delta - round(delta)) < 1e-9:
                label = "2-look-reaim%+d" % int(delta)
            try:
                self.servo(joints)
                state = self.client.state()
                captured = self.vision.capture(label=label)
                measured = self.vision.locate(target=self._target_name())
            except Exception as error:                       # noqa: BLE001 —— 试错路径，失败就换方向
                attempts.append({"label": label, "ok": False,
                                 "why": "%s: %s" % (type(error).__name__, error)})
                log.info("批量观察：改取景 %s 也没成（%s）", label, error)
                continue
            camera_base = np.asarray(state["camera_pose"], dtype=float)
            look = self._observation_from_measured(measured, camera_base, label)
            if isinstance(captured, dict):
                snapshot_id = str(captured.get("snapshot_id") or "")
                frame_id = str(captured.get("frame_id") or "")
                captured_at = captured.get("captured_at")
            else:
                snapshot_id = str(captured or "")
                frame_id = ""
                captured_at = None
            look["batch"] = {"pose": label, "index": 0, "tried": 1, "names": [label],
                             "joints_deg": [round(float(v), 2) for v in joints],
                             "reaim_from": base["name"],
                             "reaim_delta_deg": round(float(delta), 2),
                             "snapshot_id": snapshot_id,
                             "frame_id": frame_id,
                             "captured_at": captured_at,
                             "capture_mono": round(time.monotonic(), 3),
                             "state": _state_snapshot(state),
                             "batch_dir": (measured.get("batch_dir")
                                           if isinstance(measured, dict) else None),
                             "attempts": attempts}
            result.setdefault("stages", {})["look_reaim"] = {
                "from": base["name"], "pose": label,
                "reaim_deg": float(sign * cfg["reaim_deg"]),
                "joints_deg": look["batch"]["joints_deg"],
                "attempts": attempts, "message": message[:200]}
            log.info("批量观察：%d 张一起问没量出来，改取景（%s，J2 %+.0f°）后单帧问一次成了",
                     len(shots), label, sign * cfg["reaim_deg"])
            return look, look["batch"]
        result.setdefault("stages", {})["look_reaim"] = {
            "from": base["name"], "attempts": attempts, "message": message[:200]}
        return None, None

    def _surface_z_guess(self):
        """批量阶段还没量过深度，只能拿场景里的常量承托面兜底（可能过时，够算角度就行）。"""
        try:
            ramp = self.scene.get("ramp") if isinstance(self.scene, dict) else None
            plane = ramp.get("plane") if isinstance(ramp, dict) else None
            point = plane.get("point") if isinstance(plane, dict) else None
            if isinstance(point, (list, tuple)) and len(point) >= 3:
                value = float(point[2])
                if np.isfinite(value):
                    return value
        except (TypeError, ValueError):                    # noqa: BLE001
            return None
        return 0.0

    # 夹爪开合多帧融合（同一相机位姿）：确认满开 → 位置斜坡匀速合拢、沿程连拍 →
    # 服务把这些帧的深度去重后逐像素取中值，指头挡住的地方用别的帧补回来。
    # 回退点：环境变量 ROBONIX_GRASP_FUSED_SWEEP=0 关掉，退回原来的观察流程；
    # 融合本身失败（拍失败/服务报错/量不出来）也自动回退，不多走一步。
    FUSED_SWEEP_FRAMES = 8

    def _fused_sweep_enabled(self) -> bool:
        raw = os.environ.get("ROBONIX_GRASP_FUSED_SWEEP", "1").strip().lower()
        return raw not in ("0", "false", "off", "no")

    def _fused_sweep_available(self) -> bool:
        """开关开着、视觉能钉帧、客户端能直接驱动夹爪、且跑得起来（有 rclpy）。"""
        if not self._fused_sweep_enabled():
            return False
        if self.vision is None or not hasattr(self.vision, "capture"):
            return False
        if (not hasattr(self.client, "_publish_command")
                or not hasattr(self.client, "_gripper_cmd")):
            return False
        try:
            import rclpy  # noqa: F401 —— 只用它判可用性，真驱动在 _observe_fused 里
        except ImportError:
            return False
        return True

    def _fused_sweep_seconds(self) -> float:
        try:
            value = float(os.environ.get("ROBONIX_GRASP_FUSED_SWEEP_S", "3.5"))
        except (TypeError, ValueError):
            value = 3.5
        return min(10.0, max(0.5, value))

    def _fused_sweep(self, label: str = "") -> dict:
        """在**当前相机位姿**做一次夹爪开合快拍（臂不动），返回这一组帧。

        满开确认 → 位置斜坡匀速合拢、沿程按时间连拍 `FUSED_SWEEP_FRAMES` 帧 → 保持一下
        → 再把指头放开。同一组帧是同一相机位姿、指头位置不同，服务的 `fuse` 能把被指头
        挡住的地方用别的帧补回来。**多机位和单机位共用这一份**：每个观察位各调一次。

        拍点跟**时间**走，不跟读回走：夹爪反馈是延迟回放（实测相机已经合到位，读回
        还停在满开），按读回定拍点会全拍在同一个姿态上。夹角爪协议没有速度字段，
        用位置斜坡（每 20 ms 一个小台阶）把合拢速度压到 `_fused_sweep_seconds()`。

        Returns:
            {"snapshot_ids": [...], "captures": [...], "joints_deg": [...],
             "camera_base": 4x4 矩阵, "elapsed_s": float}

        Raises:
            RuntimeError: 不可用或拍失败；无论成败，指头都会在 finally 里放开。
        """
        if not self._fused_sweep_available():
            raise RuntimeError("融合快拍不可用（开关关/视觉或客户端不支持）")
        import rclpy
        prefix = label or "fuse"
        shots = []
        captures = []
        joints_deg = []
        started = 0.0
        try:
            state = self.client.state()
            current = float(state["gripper_m"])
            if current < self._opening_m() - GRIPPER_FULL_OPEN_TOL_M:
                current = self.client.gripper(self._opening_m())
                state = self.client.state()
            camera_base = np.asarray(state["camera_pose"], dtype=float)
            # 快拍期间臂不动，关节角取一次就够；每 20 ms 再读一次 state() 要 spin + 算正解。
            joints_deg = list(state["joints_deg"])

            def snap(tag: str) -> None:
                captured = self.vision.capture(label="%s-%s" % (prefix, tag))
                shots.append(str(captured.get("snapshot_id") if isinstance(captured, dict)
                                 else captured))
                captures.append(captured)

            snap("open")
            start_mm = current * 1000.0
            sweep_s = self._fused_sweep_seconds()
            total = max(2, int(self.FUSED_SWEEP_FRAMES))
            capture_at = [k / float(total - 1) for k in range(1, total - 1)]
            started = time.monotonic()               # 斜坡从满开后开始计时
            while True:
                frac = min(1.0, (time.monotonic() - started) / sweep_s)
                self.client._gripper_cmd = (start_mm + (5.0 - start_mm) * frac) / 1000.0
                self.client._publish_command(
                    joints_deg, self.client._gripper_cmd)
                rclpy.spin_once(self.client, timeout_sec=0.02)
                if capture_at and frac >= capture_at[0] - 1e-9:
                    capture_at.pop(0)
                    snap("%02d" % len(shots))
                if frac >= 1.0:
                    break
            hold_end = time.monotonic() + 0.4
            while time.monotonic() < hold_end:
                self.client._publish_command(
                    joints_deg, self.client._gripper_cmd)
                rclpy.spin_once(self.client, timeout_sec=0.02)
            snap("%02d" % len(shots))
            return {"snapshot_ids": shots, "captures": captures,
                    "joints_deg": joints_deg, "camera_base": camera_base,
                    "elapsed_s": round(time.monotonic() - started, 2)}
        finally:
            # 把指头放开：命令式，不等延迟回读；下爪前 ensure_gripper_open 还会再确认。
            try:
                if joints_deg:
                    self.client._gripper_cmd = self._opening_m()
                    for _ in range(10):
                        self.client._publish_command(
                            joints_deg, self.client._gripper_cmd)
                        rclpy.spin_once(self.client, timeout_sec=0.02)
            except Exception:                        # noqa: BLE001 —— 放开失败不改变结论
                pass

    def _observe_fused(self, result: dict) -> tuple:
        """标称拍照位的融合快拍看一眼。成功返回 (look, info)，失败返回 (None, info)。

        多机位跑不了/没量出来时的回退：只用标称位这一站做一次 `_fused_sweep`。
        """
        info = {"enabled": True}
        if not self._fused_sweep_available():
            info["why"] = "融合快拍不可用（开关关/视觉或客户端不支持）"
            return None, info
        try:
            sweep = self._fused_sweep(label="fuse")
        except Exception as error:                   # noqa: BLE001 —— 回退路径，不抛
            info["why"] = "%s: %s" % (type(error).__name__, error)
            return None, info
        shots = sweep["snapshot_ids"]
        try:
            measured = self.vision.locate_batch(target=self._target_name(),
                                                snapshot_ids=shots,
                                                max_images=len(shots), fuse=True)
            look = self._observation_from_measured(measured, sweep["camera_base"], "fused")
            info.update({"frames": len(shots),
                         "fuse": measured.get("fuse"),
                         "elapsed_s": sweep["elapsed_s"]})
            log.info("融合快拍：%d 帧，融合无效 %s%%，用时 %.1f s",
                     len(shots), (measured.get("fuse") or {}).get("invalid_pct"),
                     info["elapsed_s"])
            return look, info
        except vision_service.VisionError as error:
            info["why"] = str(error)
            return None, info
        except Exception as error:                   # noqa: BLE001 —— 回退路径，不抛
            info["why"] = "%s: %s" % (type(error).__name__, error)
            return None, info

    def _observe(self, result: dict) -> tuple:
        """第 1、2 步：去拍照位看一眼；看不准、且是"这一眼没量出来"那类失败，才换几个
        自动规划的观察位再找，找到即停；全看不准则回标称位。

        观察位分两层（**多锚点**）：
          - 锚点 = 一个"合格观察姿势"。第一个锚点是标称拍照位（标定教好的），之后的锚点
            来自清单 `observe_scan.anchors_deg`（人示教/指定的其它观察位）；
          - 每个锚点周围再规划最多 `max_views` 个扫描位。
        顺序：标称位扫完 → 锚点 1 看一眼、再围它扫 → 锚点 2 …。每个锚点自己先看一眼，
        它看准了就不扫它周围（人给的姿势本来就是好视角）。**每个锚点的支撑面高度都拿
        它自己那一帧深度重估**：标称位看到地面、第二个观察位看到桌面时，两者差 0.7 m，
        用同一个高度去规划会把锚点周围的扫描位全打到地面上去。

        为什么**先**标称位：那一站是标定教好的，相机离物体约 0.6 m，深度和框都量得最准；
        换观察位是**补救**，不是常规路径——每换一次都要动臂，代价好几秒。
        为什么只在"测量失败"时才换：连不上服务 / 服务回了非 200，换个角度不会变好，
        白走几趟反而耽误时间（见 retryable_measurement_failure）。

        Returns:
            (look, scan_stage)。look 是最后那一眼的结果（成功时就是成功那一份）；
            scan_stage 为 None 表示"没扫"（标称位就看准了），否则是一份记录——扫没扫、
            支撑面按多高算、每个锚点走到没有/规划了哪些位姿/每个位姿成没成、赢的是哪个
            锚点的第几个。没扫的时候也把键摆齐（attempts/anchors 为空），读日志的人不用猜。
        """
        # ---- 0. 演练模式（dry-run）：没有真物体也要看完整条动作链 ----
        # 现场反复摆物体太麻烦时用：跳过"找物体"，直接在配置的基座系目标点上
        # 假装量到了（承托面 + 顶面 + 长轴 + 闭合方向 + 宽度），后面 4~8 步
        # （规划 / 悬停 / 下爪 / 合爪 / 抬起 / 回位）照常跑。**不会夹到任何东西**，
        # 结果里带 dry_run=True，日志会写明"演练"。
        dry_look = self._dry_run_look()
        if dry_look is not None:
            result["stages"]["photo"] = {"dry_run": True, "skipped": True}
            result["stages"]["look_photo"] = {"dry_run": True}
            result["dry_run"] = True
            log.warning("dry-run 演练：跳过找物体，用虚拟目标点 top=%s surface_z=%.4f m 走完"
                        "规划→悬停→下爪→合爪→抬起→回位（夹爪里不会有东西）",
                        [round(float(v), 4) for v in dry_look["top_point"]],
                        float(dry_look["plane"]["point"][2]))
            return dry_look, None

        # ---- 0.5 复用 observe 刚量过的结果（省掉再走一趟 + 再问一次 VLM） ----
        cached = self._take_cached_look()
        if cached is not None:
            cached_look, age_s, cached_joints = cached
            result["stages"]["photo"] = {
                "reused_look": True,
                "age_s": round(float(age_s), 1),
                "look_joints_deg": [round(float(v), 2) for v in cached_joints],
            }
            result["stages"]["look_photo"] = cached_look.get("report")
            log.info("复用 %.1f s 前 observe 的测量（目标「%s」没变、臂没挪窝），"
                     "跳过找物体", age_s, self._target_name())
            return cached_look, None

        # ---- 1. 去拍照位：固定姿势；**张开夹爪**（手指挡在镜头前就没法拍了） ----
        # 但批量观察开着时**不先去标称位**：那一站只是候选之一，先去就等于先白走一趟
        # （实测 15:25 那轮：日志里先出现一个"非 home"的位姿再按高度顺序拍）。
        # 批量模式在拍第一张（home 位，最低）时就位、顺手张爪；批量失败回退时再回标称位。
        photo_joints = self._photo_pose()
        batch_first = False
        try:
            batch_first = (bool(self._batch_config().get("enabled"))
                           and len(self._batch_poses()) >= 2)
        except Exception as error:                   # noqa: BLE001 —— 判不出来就按老路子走
            log.warning("批量观察：预判是否启用失败（%s: %s），先回标称位",
                        type(error).__name__, error)
            batch_first = False
        if batch_first:
            result["stages"]["photo"] = {"target_joints_deg": [round(float(v), 2)
                                                               for v in photo_joints],
                                         "deferred_to_batch": True}
            log.info("批量观察：先不单独回标称位，直接从最低的观察位开始拍")
        else:
            self.servo(photo_joints)
            open_actual = self.client.gripper(self._opening_m())
            result["stages"]["photo"] = {
                "target_joints_deg": [round(float(v), 2) for v in photo_joints],
                "actual_joints_deg": [round(float(v), 2)
                                      for v in self.client.state()["joints_deg"]],
                "opening_mm": round(open_actual * 1000, 1)}

        started = time.monotonic()

        def stage(**overrides) -> dict:
            """扫描记录的统一形状：没扫时也把键摆齐，读的人不用猜哪个键可能不在。"""
            record = {"enabled": True, "triggered": False, "surface_z_m": None,
                      "anchors": [], "winning_anchor": None,
                      "planned": [], "notes": [], "attempts": [],
                      "winning_index": None, "returned_to_nominal": False,
                      "elapsed_s": None}
            record.update(overrides)
            record["elapsed_s"] = round(time.monotonic() - started, 3)
            return record

        def snap_look_joints() -> None:
            """记下**这一眼是在哪副关节角上看的**（照片位，还是某个备用观察位）。"""
            result["stages"]["photo"]["look_joints_deg"] = [
                round(float(v), 2) for v in self.client.state()["joints_deg"]]

        # ---- 2. 批量观察（可选）：先把候选位姿一排拍完，再一次请求问大模型 ----
        #    每个观察位先做一次夹爪开合融合快拍（同一机位多帧取中值），再一排一起问。
        #    命中就直接返回（省掉"每拍一张问一次"的往返）；没量出来再走下面的一眼一调。
        batch_look, batch_info = self._observe_batch(result)
        if batch_look is not None and batch_look.get("ok"):
            result["stages"]["look_photo"] = batch_look.get("report")
            result["stages"]["photo"]["look_joints_deg"] = batch_info.get("joints_deg")
            return batch_look, stage(
                batch=batch_info,
                notes=["批量观察：拍 %d 个机位后一次请求，选中「%s」"
                       % (batch_info.get("tried"), batch_info.get("pose"))])

        # ---- 2.5 标称位的融合快拍：批量没开/没成时的回退（默认开；环境变量
        #        ROBONIX_GRASP_FUSED_SWEEP=0 关掉） ----
        #    在标称拍照位做：满开确认 → 匀速合拢沿程连拍 → 服务把同一位姿的多帧深度
        #    去重后取中值。失败就回退下面原来的观察流程（一眼一调），不留半成品。
        if batch_first:
            # 批量没成（或者被跳过）——回标称位，这里才是"标称位先看一眼"的常规入口。
            self.servo(photo_joints)
            open_actual = self.client.gripper(self._opening_m())
            result["stages"]["photo"] = {
                "target_joints_deg": [round(float(v), 2) for v in photo_joints],
                "actual_joints_deg": [round(float(v), 2)
                                      for v in self.client.state()["joints_deg"]],
                "opening_mm": round(open_actual * 1000, 1)}
        if self._fused_sweep_available():
            fused_look, fused_info = self._observe_fused(result)
            result["stages"]["fused_sweep"] = fused_info
            if fused_look is not None and fused_look.get("ok"):
                result["stages"]["look_photo"] = fused_look.get("report")
                snap_look_joints()
                return fused_look, stage(
                    fused=fused_info,
                    notes=["融合快拍：%d 帧，服务融合无效 %s%%"
                           % (fused_info.get("frames"),
                              (fused_info.get("fuse") or {}).get("invalid_pct"))])
            log.warning("融合快拍没成（%s），回退原来的观察流程", fused_info.get("why"))

        # ---- 3. 拍照检测：物体在哪、承托面朝哪 ----
        look = self._look("2-look-photo")
        result["stages"]["look_photo"] = look.get("report")
        snap_look_joints()
        if look["ok"]:
            return look, None                     # 标称位就看清了：多一步都不走

        if observe_scan is None:
            return look, stage(
                enabled=False,
                notes=["这个包里没有 observe_scan 模块（多观察位扫描）——"
                       "只按标称位这一眼处理，不换观察位"])
        try:
            config = observe_scan.merged_config(self.observe_scan_config)
        except Exception as error:                # noqa: BLE001 —— 配置坏了不该拖垮整轮
            log.warning("observe_scan 配置不合法（%s: %s），本次不扫",
                        type(error).__name__, error)
            return look, stage(notes=["observe_scan 配置不合法（%s: %s），本次不扫"
                                      % (type(error).__name__, error)])
        if not bool(config.get("enabled", True)):
            return look, stage(enabled=False,
                               notes=["部署配置里关了多观察位扫描（observe_scan.enabled=false）"])
        if not look.get("retryable"):
            return look, stage(notes=[
                "这一眼失败不是\"没量出来\"那一类（kind=%s），换观察位也没用，不扫"
                % (look.get("kind") or "未提供（旧客户端）")])

        # 支撑面高度先验：从**刚拍的那一帧**深度里估。不读配置里的 table_height_m——
        # 实测它比现场地面高 0.39 m（配置是旧的），拿它当平面筛出来的位姿全在错误高度上。
        # 每个锚点还会在走到位后用它自己那一帧重估一次（见 _estimate_surface_z_from_capture）。
        surface_z = self._estimate_surface_z_from_capture(config)
        notes = []
        if surface_z is None:
            # 兜底：scene 里那个常量承托面（real_adapter 按 table_height_m 拼的，只进诊断）。
            # 它可能过时，所以只在"深度估不出来"时用，并在 notes 里写明来源。
            ramp = self.scene.get("ramp") if isinstance(self.scene, dict) else None
            plane = ramp.get("plane") if isinstance(ramp, dict) else None
            point = plane.get("point") if isinstance(plane, dict) else None
            if isinstance(point, (list, tuple)) and len(point) >= 3:
                surface_z = float(point[2])
                notes.append("这一帧深度估不出支撑面高度，退回配置里的常量平面 z=%.3f m"
                             % surface_z)
        if surface_z is None:
            notes.append("这一帧深度里估不出支撑面高度，配置里也没有可用的承托面常量，"
                         "没法筛观察位，不扫")
            return look, stage(notes=notes)

        # ---- 多锚点：标称位（已看过）→ 绕标称位扫 → 锚点 1 看一眼 → 绕锚点 1 扫 → 锚点 2 …
        #      （锚点来自清单 observe_scan.anchors_deg；不配就是原来"只在标称位周围扫"）
        anchor_list = [("标称位", list(self._photo_pose()))]
        seen_poses = [list(self._photo_pose())]
        for order, joints in enumerate(config.get("anchors_deg") or [], start=1):
            try:
                joints = [float(v) for v in joints]
            except (TypeError, ValueError):
                notes.append("anchors_deg 第 %d 组不是 6 个数，跳过" % order)
                continue
            # 防御性校验：真 merged_config 会先把这里校一遍（写错整份配置报错），但测试桩/
            # 旧模块给的 config 未必。走到一个 6 个角以外的位姿会直接炸伺服，不如不扫。
            if len(joints) != 6 or not all(np.isfinite(joints)):
                notes.append("anchors_deg 第 %d 组不是 6 个有限的关节角，跳过" % order)
                continue
            if self._pose_seen(joints, seen_poses):
                notes.append("anchors_deg 第 %d 组跟前面的锚点几乎是同一个位姿，跳过" % order)
                continue
            anchor_list.append(("锚点 %d" % order, joints))

        # 逐眼回退也按同一口径排序（相机高度从低到高，home 位最低通常排第一），
        # 免得批量失败后回退时的扫描顺序和批量那次不一致。
        anchor_list = self._sort_poses_by_height(anchor_list)

        anchors = []
        attempts = []
        winning_anchor = None
        winning_view = None
        moved = False
        stop_reason = ""
        for anchor_index, (anchor_name, anchor_joints) in enumerate(anchor_list):
            record = {"anchor_index": anchor_index, "name": anchor_name,
                      "joints_deg": [round(float(v), 2) for v in anchor_joints],
                      "look": None, "surface_z_m": None, "planned": [], "notes": [],
                      "attempts": [], "winning_view": None}
            anchors.append(record)
            if anchor_index > 0:
                # 先走到这个锚点看一眼：它是人给的"合格观察位"，它自己看准了就不用再扫。
                if self._pose_seen(anchor_joints, seen_poses):
                    # 这个位姿前面已经看过（比如锚点就是标称位周围某个扫描位）：
                    # 再看第二眼没有新信息，直接围它扫。
                    record["look"] = {"skipped": "这个位姿前面已经看过，不再看第二眼"}
                    record["notes"].append("锚点跟已经看过的位姿相同：跳过它自己那一照，只围它扫")
                else:
                    # 锚点是人挑的角度：只判"根本看不到"，不去重（去重会把它们当成重复）。
                    verdict = self._gate_screen(anchor_joints, surface_z, dedupe=False)
                    if verdict is not None and not verdict["ok"]:
                        record["look"] = {"skipped": verdict["reason"]}
                        record["notes"].append(verdict["reason"])
                        log.info("%s 几何预筛跳过这一照：%s", anchor_name,
                                 verdict["reason"])
                    else:
                        achieved = self.servo(anchor_joints)
                        self._gate_mark(achieved if achieved else anchor_joints, surface_z)
                        moved = True
                        seen_poses.append(list(anchor_joints))
                        look = self._look("2-look-anchor-%d" % anchor_index)
                    result["stages"]["look_photo"] = look.get("report")
                    snap_look_joints()
                    record["look"] = {"ok": bool(look["ok"]), "why": look.get("why")}
                    if look["ok"]:
                        winning_anchor, winning_view = anchor_index, -1
                        log.info("%s 自己就看准了，不用再扫", anchor_name)
                        break
                    if not look.get("retryable"):
                        record["look"]["stopped"] = "失败不可重试，停止扫描"
                        stop_reason = ("%s 看一眼失败且不可重试（kind=%s），停止扫描"
                                       % (anchor_name, look.get("kind")))
                        log.info("%s 看一眼失败且不可重试（kind=%s），停止扫描",
                                 anchor_name, look.get("kind"))
                        break
            # 每个锚点用它自己那一帧的支撑面：走到锚点后拍的那一眼，看到的是地面还是桌面，
            # 决定了围它扫的位姿该往多高打。跳过那一照（重复位姿）时没有新帧，沿用上一个。
            anchor_surface_z = surface_z
            if anchor_index > 0 and record["look"] and record["look"].get("ok") is False:
                estimated = self._estimate_surface_z_from_capture(config)
                if estimated is None:
                    record["notes"].append("这个锚点那一帧估不出支撑面高度，沿用上一个面高 "
                                           "z=%.3f m" % surface_z)
                else:
                    anchor_surface_z = estimated
                    record["notes"].append("按这个锚点自己那一帧重估支撑面高度 z=%.3f m"
                                           % estimated)
            record["surface_z_m"] = (None if anchor_surface_z is None
                                     else round(float(anchor_surface_z), 4))
            # 部署配置里可以关掉"备用观察位"（plan_views: false）：只拍锚点本身，
            # 不再围绕它规划扫描位。批量观察模式本来也不含扫描位，两边行为就一致了。
            if self.observe_scan_config.get("plan_views") is False:
                record["notes"].append("已按部署配置关闭备用观察位（只拍这个锚点本身）")
                log.info("%s：plan_views=false，不做备用观察位扫描", anchor_name)
                continue
            try:
                plan = observe_scan.plan_views(self.calib, anchor_joints,
                                               float(anchor_surface_z), config)
            except Exception as error:            # noqa: BLE001 —— 规划器炸了也不能拖垮抓取
                log.warning("规划 %s 的观察位出错（%s: %s），跳过这个锚点",
                            anchor_name, type(error).__name__, error)
                record["notes"].append("规划观察位出错（%s: %s），跳过这个锚点"
                                       % (type(error).__name__, error))
                continue
            record["planned"] = list(plan.get("views") or [])
            # 覆盖大的先看：早停省下来的就是后面几眼的时间。
            if self.gate is not None and record["planned"]:
                try:
                    record["planned"] = self.gate.order(record["planned"],
                                                        anchor_surface_z)
                except Exception as error:           # noqa: BLE001 —— fail-open
                    log.warning("几何预筛排序出错（%s: %s），按规划器原序",
                                type(error).__name__, error)
            record["notes"].extend(plan.get("notes") or [])
            if not plan.get("ok") or not record["planned"]:
                if plan.get("ok"):
                    record["notes"].append("规划器没给出可用的备用观察位")
                continue
            for view_index, view in enumerate(record["planned"]):
                target = [float(v) for v in view.get("joints_deg") or []]
                if len(target) != 6:
                    record["notes"].append("第 %d 个扫描位的关节角不是 6 个，跳过"
                                           % (view_index + 1))
                    continue
                if self._pose_seen(target, seen_poses):
                    record["notes"].append("第 %d 个扫描位跟已经看过的位姿几乎相同，跳过"
                                           % (view_index + 1))
                    continue
                label = ("2-look-scan-%d" % view_index if anchor_index == 0
                         else "2-look-anchor%d-scan-%d" % (anchor_index, view_index))
                verdict = self._gate_screen(target, anchor_surface_z)
                if verdict is not None and not verdict["ok"]:
                    record["notes"].append("第 %d 个扫描位几何预筛跳过：%s"
                                           % (view_index + 1, verdict["reason"]))
                    attempts.append({
                        "anchor_index": anchor_index, "index": view_index,
                        "joints_deg": [round(float(v), 2) for v in target],
                        "ok": False, "skipped": verdict["reason"]})
                    log.info("%s 几何预筛跳过：%s", label, verdict["reason"])
                    continue
                achieved = self.servo(target)
                self._gate_mark(achieved if achieved else target, anchor_surface_z)
                moved = True
                seen_poses.append(target)
                look = self._look(label)
                result["stages"]["look_photo"] = look.get("report")
                snap_look_joints()
                attempt = {
                    "anchor_index": anchor_index,
                    "index": view_index,
                    "joints_deg": [round(v, 2) for v in target],
                    "aim_m": [round(float(v), 4) for v in view.get("aim_m") or []],
                    "distance_m": (None if view.get("distance_m") is None
                                   else round(float(view["distance_m"]), 4)),
                    "view_angle_deg": (None if view.get("view_angle_deg") is None
                                       else round(float(view["view_angle_deg"]), 2)),
                    "deviation_deg": (None if view.get("deviation_deg") is None
                                      else round(float(view["deviation_deg"]), 2)),
                    "ok": bool(look["ok"])}
                if not look["ok"]:
                    attempt["why"] = look.get("why")
                    attempt["retryable"] = bool(look.get("retryable"))
                record["attempts"].append(attempt)
                attempts.append(attempt)
                if look["ok"]:
                    winning_anchor, winning_view = anchor_index, view_index
                    record["winning_view"] = view_index
                    log.info("%s 的第 %d 个观察位看准了（相对该锚点关节偏移 %.1f°）",
                             anchor_name, view_index + 1, attempt["deviation_deg"] or 0.0)
                    break
                if not look.get("retryable"):
                    # 连不上/服务报错：再换下一个观察位也是同样的下场，别白走。
                    attempt["stopped"] = "失败不可重试，停止扫描"
                    stop_reason = ("%s 的第 %d 个观察位失败且不可重试（kind=%s），停止扫描"
                                   % (anchor_name, view_index + 1, look.get("kind")))
                    log.info("%s 的第 %d 个观察位失败且不可重试（kind=%s），停止扫描",
                             anchor_name, view_index + 1, look.get("kind"))
                    break
            if winning_anchor is not None or stop_reason:
                break
        if winning_anchor is None and moved:
            # 全看不准：回标称位。**不留在某个随手选的观察位**——人过来看现场时，
            # 臂停在标称拍照位才跟"这一轮没成"对得上，下一轮也从同一处起手。
            self.servo(self._photo_pose())

        # 顶层 notes 把各锚点/规划器的说明都带出来（只看 notes 也能查原因）。
        for record in anchors:
            for note in record["notes"]:
                notes.append(note if record["anchor_index"] == 0
                             else "%s：%s" % (record["name"], note))
        if stop_reason:
            notes.append(stop_reason)
        # 兼容老读法：planned / attempts / winning_index 取"赢的那个锚点"那一份（没赢就取
        # 最后一个真的规划过的锚点）；多锚点的完整记录在 anchors 里。
        focus = anchors[0]
        if winning_anchor is not None:
            focus = anchors[winning_anchor]
        else:
            for record in reversed(anchors):
                if record["planned"] or record["attempts"]:
                    focus = record
                    break
        triggered = bool(attempts) or any(record["look"] is not None for record in anchors)
        return look, stage(
            triggered=triggered, surface_z_m=surface_z, anchors=anchors,
            winning_anchor=winning_anchor,
            winning_index=(winning_view if winning_view is not None and winning_view >= 0
                           else None),
            planned=list(focus["planned"]), notes=notes, attempts=attempts,
            look_gate=(None if self.gate is None else self.gate.summary()),
            returned_to_nominal=(winning_anchor is None and moved))

    # 规划被拒（够不着/太斜/横向差太多）时，最多再换几个观察位重新规划一次。
    # 注意与 _observe 的分工：_observe 是"看不清 → 换个位子看"；这里是"看得清、
    # 但这一爪规划不过关 → 换个视角，臂的姿态/残余误差可能就好起来了"。0 = 关掉。
    PLAN_RETRY_VIEWS = 4

    def _plan_and_reach(self, look: dict) -> dict:
        """用这一眼的测量解一次抓取 + 可达解（纯数学，不碰硬件）。"""
        plan = grasp.plan(look["top_point"], look["plane"], look["long_axis"],
                          look["closing"], look["footprint_width"], self.calib.gripper)
        if not plan["ok"]:
            return {"ok": False, "kind": "plan", "why": "；".join(plan["problems"]),
                    "plan": plan}
        reach = motion.plan_reach(self.calib, plan,
                                  tilt_limit_deg=grasp.MAX_OBLIQUITY_DEG, n_starts=8)
        if not reach["ok"]:
            return {"ok": False, "kind": "reach", "why": reach.get("why", ""),
                    "plan": plan, "reach": reach}
        return {"ok": True, "kind": "ok", "plan": plan, "reach": reach}

    def _plan_retry_views(self) -> list:
        """规划被拒时可换的观察位（只给位姿，不在这里移动/观测）。

        复用 observe_scan 的撒点器（与 _observe 同一套配置、同一批锚点），但目的不同：
        这里要的不是"看得清"，而是换一个视角重新规划——远端/低点那些位置，稍微换个
        距离和角度，IK 的姿态差和横向残余往往就从 20 mm 掉到几毫米。

        可选键 `observe_scan.plan_retry_views`（整数，默认 4，0 关闭）。merged_config
        会忽略不认识的键，所以这里直接读原始配置。
        """
        if observe_scan is None:
            return self._plan_retry_batch_views()
        if self.observe_scan_config.get("plan_views") is False:
            # 关掉「自动规划观察位」不等于"没有别的位可换"：批量观察的那几个候选位
            # 本身就是挑过的相机位。现场实测（胡萝卜放纸箱盖）：批量观察选中 rec2 那一张，
            # 承托面偏 23.5° → planner 报「姿态偏 23.4°，超过允许的 20°」，而同一场景的
            # 标称位只有 3.1°。退回批量候选位重看一眼就能规划，不必真的撒点。
            return self._plan_retry_batch_views()
        try:
            limit = int(self.observe_scan_config.get("plan_retry_views",
                                                     self.PLAN_RETRY_VIEWS)
                        or 0)
        except (TypeError, ValueError):
            limit = self.PLAN_RETRY_VIEWS
        if limit <= 0:
            return []
        try:
            config = observe_scan.merged_config(self.observe_scan_config)
        except Exception:                        # noqa: BLE001 —— 补救路径，坏了就当没有
            return []
        if not bool(config.get("enabled", True)):
            return []
        surface_z = self._estimate_surface_z_from_capture(config)
        if surface_z is None:
            ramp = self.scene.get("ramp") if isinstance(self.scene, dict) else None
            plane = ramp.get("plane") if isinstance(ramp, dict) else None
            point = plane.get("point") if isinstance(plane, dict) else None
            if isinstance(point, (list, tuple)) and len(point) >= 3:
                surface_z = float(point[2])
        if surface_z is None:
            return []
        anchors = [list(self._photo_pose())]
        for joints in config.get("anchors_deg") or []:
            try:
                joints = [float(v) for v in joints]
            except (TypeError, ValueError):
                continue
            if len(joints) == 6 and all(np.isfinite(joints)):
                anchors.append(joints)
        views = []
        seen = [list(self._photo_pose())]
        for anchor_joints in anchors:
            try:
                plan = observe_scan.plan_views(self.calib, anchor_joints,
                                               float(surface_z), config)
            except Exception as error:            # noqa: BLE001 —— 规划器炸了不该拖垮抓取
                log.warning("规划重试观察位出错（%s: %s），跳过这个锚点",
                            type(error).__name__, error)
                continue
            for view in plan.get("views") or []:
                target = [float(v) for v in view.get("joints_deg") or []]
                if len(target) != 6 or self._pose_seen(target, seen):
                    continue
                seen.append(target)
                views.append({"label": "3-plan-retry-%d" % (len(views) + 1),
                              "joints_deg": target,
                              "deviation_deg": view.get("deviation_deg")})
                if len(views) >= limit:
                    return views
        return views

    def _plan_retry_batch_views(self) -> list:
        """plan_views 关掉时的退路：直接换用批量观察的那几个候选位再看一眼。

        批量观察已经证明这些位"看得见目标"（否则那张图不会进候选），规划被拒往往只是
        某一站的承托面量歪了。退回标称位/其它锚点重看一眼，比在标称位周围重新撒点更省
        时间，也不依赖 `observe_scan.plan_views`。标称位本身已经规划过一次，跳过它。

        Returns:
            [{"label": "3-plan-retry-<位名>", "joints_deg": [...], "deviation_deg": None}, ...]
        """
        try:
            if not self._batch_config().get("enabled"):
                return []
            poses = self._batch_poses()
        except Exception as error:                   # noqa: BLE001 —— 补救路径，坏了就当没有
            log.warning("规划重试：取批量候选位失败（%s: %s），不换位",
                        type(error).__name__, error)
            return []
        try:
            limit = int(self.observe_scan_config.get("plan_retry_views",
                                                     self.PLAN_RETRY_VIEWS) or 0)
        except (TypeError, ValueError):
            limit = self.PLAN_RETRY_VIEWS
        if limit <= 0:
            return []
        photo = list(self._photo_pose())
        views = []
        for name, joints in poses:
            target = [float(v) for v in joints]
            if self._pose_seen(target, [photo]):
                continue                             # 标称位已经试过，别重复拍
            views.append({"label": "3-plan-retry-%s" % name,
                          "joints_deg": target,
                          "deviation_deg": None})
            if len(views) >= limit:
                break
        if views:
            log.info("规划重试：改用批量候选位重新看 %d 个（%s）",
                     len(views), "、".join(view["label"] for view in views))
        return views

    def _walk_to_hover(self, hover_tip, look: dict, grasp_tip=None) -> dict:
        """走到悬停位（物体上方 10 厘米），返回实到的关节角。

        `grasp_tip` 是计划真正的抓取点（含 grasp.plan 的 GRASP_TIP_RAISE_M）：悬停的
        加试要用它算下爪的接近点。**不要在这里另估一个**——漏掉抬升的那个估计点比实际
        下爪深 10 mm，会把能下爪的悬停误拒。


        工具轴**严格垂直于承托面**（tilt_limit_deg=0）：悬停是下爪那一步的起点，
        也是抬起要回的坐标，姿势得跟抓取一致——放斜的悬停在下一步再转回来，就是
        那类"先转过去再转回来"的多余动作。

        绕轴的闭合方向也照**抓取计划那条规则**来（物体长轴在平面上的垂线），并且用
        同一眼的检测结果：悬停按别的方向站（比如随手取 x 轴），下一步规划出来的抓取
        姿态就会差出几十度，下爪时腕子要在物体上方转一大圈——实测差 110°，被关节
        移动闸挡住，那一轮就是"悬停到位了、下爪一步不走"。
        """
        normal = np.asarray(look["plane"]["normal"], dtype=float)
        # 长轴和闭合方向由**视觉服务**算好带回来（它在相机系里从框和角度推出来，_look 已经
        # 转到基座系）。本文件不再从像素推——见视觉服务 grasp_geometry。
        long_axis = np.asarray(look["long_axis"], dtype=float)
        rough = {"ok": True, "problems": [], "plane": look["plane"],
                 "grasp_tip": np.asarray(hover_tip, dtype=float).tolist(),
                 "approach": (-normal).tolist(),
                 "closing": np.asarray(look["closing"], dtype=float).tolist()}
        # 站得住还不够：从这儿还得下得去。悬停解和抓取解落在**两支不同臂型**上时
        # （肘上/肘下那种差别），下爪要整条臂重排上百毫米——坡度 48.7° 且斜坡推到边
        # 的摆法下实测 J2 要转 96°、J6 109°，被关节移动闸挡住，那一轮就是"悬停到位、
        # 下爪一步不走"。所以把计划的抓取点也按真正下爪那条路解一遍，解不下去就换个
        # 闭合方向重站。
        def descends_from(solved) -> bool:
            """从这副悬停姿势出发，下爪那一步做不做得到。"""
            if grasp_tip is None or not hasattr(self.calib, "seed"):
                return True                      # 没有抓取点 / 没有 seed 的标定对象不预判
            approach = motion.approach_tip(grasp_tip, -normal,
                                           CONTACT_COARSE_GAP_MM / 1000.0)
            self.calib.seed(solved["joints_deg"])
            # 判据必须和真正下爪那一段**同一套**：下爪走的是接近点，够不着时
            # clamp_reachable 会先把目标收回来——只比 IK 残差会把"要收回"的姿势放过去。
            check = motion.descent_feasible(
                self.calib, approach, np.asarray(solved["rotation"], dtype=float),
                settled_m=grasp.descend_settled_m(self.calib.gripper,
                                                  look.get("footprint_width")),
                max_joint_move_deg=DESCEND_MAX_JOINT_MOVE_DEG, n_starts=8)
            return check["ok"]

        # n_starts=8：IK 换成"早认输 + 铺种子"之后，单次尝试放弃了早，预算得跟着涨——
        # 实测工作区 120 个目标，预算 3/4/8 分别到位 87/93/116 个，8 是拐点。
        # 悬停的约束只留一条：**从这儿能一步下到抓取点**（validate=descends_from）。
        # 其余全放开，理由是这个函数自己的注释——"悬停只是路过，下爪的目标是按实到的
        # 爪尖算的"：下爪那一步是从臂实到的关节角重新解 IK，悬停偏几毫米会被它吃掉，
        # 横向/沿轴那两条判据在悬停这儿是冗余的（在抓取那一步才有意义）。
        # 接近方向也从"只许严格垂直"放开到和抓取同档：这个位置上竖直朝下的姿势
        # 关节够不到（实测差 29 mm、姿态还歪了 7°），放斜 10° 就精确到位 1.09 mm——
        # 而姿势一旦成立，descends_from 会保证下爪那一步仍然做得成。
        reach = motion.plan_reach(self.calib, rough,
                                  tilt_limit_deg=HOVER_OBLIQUITY_DEG,
                                  n_starts=8, step_deg=45.0, validate=descends_from,
                                  closing_tol_deg=HOVER_CLOSING_TOL_DEG,
                                  lateral_tol_m=HOVER_LATERAL_TOL_M,
                                  along_tol_m=HOVER_ALONG_TOL_M)
        if not reach["ok"]:
            if reach.get("validate_rejected"):
                # 站得住、但"从这儿下不去"的候选被加试挡掉了，而且没有更好的。这不是
                # "解不出来"，是**这个摆法下没有既能站住又能直落下去的姿态**：能站住的
                # 那几支，下爪要么整条臂换臂型（超过关节移动闸的 70°），要么接近点
                # 够不着（可达性要收回 >6 mm）；能下爪的那支，又站不到悬停点上。
                # 实测坡度 48.7° + 斜坡推到边时就是这样。
                return {"ok": False, "failure_kind": "out_of_reach",
                        "why": "方块正上方 10 厘米处站着容易，但站住之后没法规规矩矩直落下去——"
                               "站得住的几支臂型，下爪要么要整条臂重新展开（超过 70° 的关节移动闸），"
                               "要么接近点够不着（可达性要收回超过 6 mm）；能一步下的那支又到不了"
                               "悬停点。多半是方块太靠外或坡太陡：把斜坡往回拉一点、或把坡度调小点再试。"}
            return {"ok": False, "failure_kind": "out_of_reach",
                    "why": reach.get("why", "")}
        target_rotation = np.asarray(reach["solved"]["rotation"], dtype=float)
        # 从臂**现在真正所在的位置**解起：plan_reach 的加试会把种子留在某个候选悬停解
        # 上，那不是臂当前的位置。2026-12-10 的现场：悬停按这个种子解出来时偏了 23 mm，
        # 却按"收回后的点"报了 0.9 mm 到位，下爪时才暴露够不着。
        if hasattr(self.calib, "seed"):
            self.calib.seed(self.client.state()["joints_deg"])
        walked = motion.move_tip(self.calib, self.servo, rough["grasp_tip"],
                                 target_rotation,
                                 rounds=4, n_starts=8, tolerance_m=HOVER_TOLERANCE_M)
        actual_joints = list(self.client.state()["joints_deg"])
        if not walked.get("ok"):
            # 悬停没走到位时必须判失败：以前这里不看 move_tip 的 ok，臂一步没动也照样
            # 打「悬停到位」，然后下爪那一步按一个根本没到过的起点去解 IK，整轮作废。
            # 实测（2026-11-12 21:12，臂处于示教模式）：误差 308 mm、姿态差 74°，
            # 日志仍写「悬停到位」。
            error_mm = (walked.get("error_m") or 0.0) * 1000.0
            last = (walked.get("history") or [{}])[-1]
            commanded = [round(float(v), 1) for v in (last.get("commanded_joints_deg") or [])]
            actual = [round(float(v), 1) for v in actual_joints]
            return {"ok": False, "failure_kind": None,
                    "error_mm": error_mm,
                    "joints_deg": actual_joints,
                    "history": walked.get("history"),
                    "why": _hover_failure_why(
                        error_mm, HOVER_TOLERANCE_M * 1000.0, commanded, actual)}
        actual_rotation = self.calib.flange(actual_joints)[:3, :3]
        # 记下**这一站站成的姿态**、它跟这一站目标姿态差多少度（伺服残差），以及每一刀
        # 的完整过程。下爪那一步用的是**另一套**目标姿态（规划解出来的那套），两者差多少
        # 见 run() 里记的 hover_vs_target_deg——那个数才是"悬停到位、下爪一步不走"的
        # 第一嫌疑（实测踩过，见本函数开头那段）。
        return {"ok": True, "tilt_deg": reach["tilt_deg"],
                "error_mm": (walked["error_m"] or 0.0) * 1000,
                "joints_deg": actual_joints,
                "target_rotation": target_rotation.tolist(),
                "actual_rotation": actual_rotation.tolist(),
                "orientation_gap_deg": orientation_gap_deg(actual_rotation, target_rotation),
                "history": walked["history"],
                "solve_debug": getattr(self.calib, "last_solve_debug", None)}

    def check(self) -> dict:
        """只"看"和"算"：拍一眼 → 检测 → 拟合承托面 → 解算抓取 → 搜可达解。**不动臂、不合爪。**

        「抓取测试」页上「检测一下」按钮走它。真抓之前先用当前画面看这一眼能不能过（框对不对、
        顶面量没量到、物体多高、够不够得着），省得每次都用一整轮实机动作去试。走的是 run()
        第 2、3 步**同一段代码**，所以它说能过、真跑就该能过；它说不通过，真跑也不用试了。
        """
        result = {"ok": False, "action": "check", "problems": [], "stages": {}}
        self._t0 = time.monotonic()
        self._run_started = time.time()
        self._run_dir = None
        look = self._look("0-check-look")
        result["stages"]["look_photo"] = look.get("report")     # 报告里与真抓一个口径
        result["stages"]["look"] = self._look_record(look)
        if not look["ok"]:
            result["problems"].append("没看准：" + look["why"])
            self._write_run_artifacts(result)
            return result
        plan = grasp.plan(look["top_point"], look["plane"], look["long_axis"],
                          look["closing"], look["footprint_width"], self.calib.gripper)
        result["stages"]["plan"] = {
            "object_height_mm": plan["object_height_m"] * 1000,
            "tip_height_mm": (plan["tip_height_m"] or 0.0) * 1000,
            "descent_mm": (plan["descent_m"] or 0.0) * 1000,
            "hover_tip_m": np.round(plan["hover_tip"], 4).tolist(),
            "grasp_tip_m": (None if plan["grasp_tip"] is None
                            else np.round(plan["grasp_tip"], 4).tolist()),
            "problems": list(plan.get("problems") or []),
        }
        if not plan["ok"]:
            result["problems"].append("计划没通过：" + "；".join(plan["problems"]))
            self._write_run_artifacts(result)
            return result
        reach = motion.plan_reach(self.calib, plan,
                                  tilt_limit_deg=grasp.MAX_OBLIQUITY_DEG, n_starts=8)
        result["stages"]["reach"] = {
            "ok": reach["ok"], "why": reach.get("why", ""),
            "tilt_deg": reach.get("tilt_deg"),
            "closing_offset_deg": reach.get("closing_offset_deg"),
            "verdict": reach.get("verdict"), "tried": reach.get("tried"),
            "tolerances": {
                "lateral_tol_m": grasp.LATERAL_TOL_M,
                "along_tol_m": grasp.ALONG_TOL_M,
                "max_obliquity_deg": grasp.MAX_OBLIQUITY_DEG,
                "closing_off_plane_tol_deg": grasp.CLOSING_OFF_PLANE_TOL_DEG,
            },
        }
        if not reach["ok"]:
            result["problems"].append("够不着：" + reach.get("why", ""))
            self._write_run_artifacts(result)
            return result
        result["ok"] = True
        self._write_run_artifacts(result)
        return result

    def run(self) -> dict:
        """执行一轮并在成功、失败、异常三种情况下都留现场证据。"""
        self._run_started = time.time()
        self._run_dir = None
        self._attempt_no = int(getattr(self, "_attempt_no", 0)) + 1
        try:
            result = self._run_impl()
        except Exception as error:
            result = {"ok": False, "action": "grasp", "environment": self.scene.get("environment"),
                      "problems": [f"{type(error).__name__}: {error}"], "stages": {},
                      "exception": f"{type(error).__name__}: {error}"}
            log.exception("抓取流程异常")
        result.setdefault("diagnostics", {})
        result["diagnostics"].update({"started_unix": self._run_started,
                                       "timings": self._timings,
                                       "capture_files": sorted(p.name for p in self.out_dir.iterdir())
                                       if self.out_dir is not None else []})
        self._write_run_artifacts(result)
        return result

    def _run_impl(self) -> dict:
        """一整轮，按固定顺序走八步：

            1 去拍照位（固定姿势）
            2 拍照检测 → 找到物体 → 算出"物体上方 10 厘米"（悬停位）并记下这个坐标
              （看不准且是"这一眼没量出来"那类失败时，先换几个自动规划的观察位再看；
               见 _observe——找到即停，全都失败就回标称位并如实报）
            3 解算抓取（顶面、承托面、框都用第 2 步那一份）：计划不过关在这儿就停，
              臂一步都不走
            4 走到悬停位
            5 下爪
            6 合抓
            7 抬起 = 走回悬停位（用第 4 步记下的坐标）
            8 回位（用开头记下的坐标）

        看只在第 2 步看：标称拍照位那一眼（看不准时再在几个备用观察位各看一眼）。
        悬停位离物体太近、深度图上看不到物体，量不出东西来。
        后面每一步只读两样：话题上量出来的当前状态、第 2 步留下的那一份测量。留在手里
        的坐标有两个——回位那一个、悬停位那一个。
        """
        result = {"ok": False, "action": "grasp", "environment": None,
                  "problems": [], "stages": {}}
        self._t0 = time.monotonic()          # 阶段计时从这里起表
        target = self.scene["target"]
        # 回位要用的那个坐标（唯一从开头留到结尾的东西）
        initial_joints_deg = list(self.client.state()["joints_deg"])

        # 每一步花多久：抓取总时长里，观察（走位 + VLM）常常占一半以上，
        # 光看总时长分不清该优化哪一步。落进 `stages.timings_s`，日志也逐段打。
        timings: dict = {}
        _stage_t = time.monotonic()

        def _mark(name: str) -> None:
            nonlocal _stage_t
            now = time.monotonic()
            timings[name] = round(now - _stage_t, 1)
            log.info("[阶段] %-10s 用时 %5.1f s", name, timings[name])
            _stage_t = now

        # ---- 1、2. 去拍照位看一眼：看清了就往下走；"这一眼没量出来"时才换几个
        #      自动规划的观察位再找（找到即停、全失败回标称位）。见 _observe ----
        look, scan_stage = self._observe(result)
        if scan_stage is not None:
            result["stages"]["observe_scan"] = scan_stage
        if not look["ok"]:
            attempts = (scan_stage or {}).get("attempts") or []
            if attempts:
                # 扫过：把"试了几个位"写进问题里，不然跟"只拍了一眼"混在一起，
                # 事后看不出到底换过角度没有。
                result["problems"].append(
                    "在拍照位和 %d 个备用观察位都没看准：%s" % (len(attempts), look["why"]))
            else:
                result["problems"].append("在拍照位没看准：" + look["why"])
            return result
        # 悬停位 = 物体上方 10 厘米，用**最后看准的那一眼**的量算（扫过就是扫描位那一份）。
        hover_tip = look["top_point"] + grasp.HOVER_M * look["plane"]["normal"]
        result["stages"]["hover_target_m"] = np.round(hover_tip, 4).tolist()

        _mark("observe")

        # ---- 3. 解算抓取：顶面、承托面、框、相机位姿都用第 2 步那一份；**先算再动** ----
        # 悬停位不拍照：相机离物体只有 ~0.24 m（爪尖顶在物体上方 10 cm，相机在夹爪上、
        # 比爪尖更靠后），已在相机最近可测距离以内——物体在深度图上是块空洞，框里的有效
        # 深度只剩旁边的桌面（实测框内有效深度 0.8%、物体正面 0）。之前拿悬停位那一眼
        # 的框内深度中位数当顶面，量到的是桌面上的点，比承托面还低 11 mm，计划就卡在
        # "顶面落在平面之下、物体太矮"。拍照位离物体 60 cm，顶面、承托面、框都量得到，
        # 四个量同出一眼，也就不存在"两眼的取样时刻对不上"。
        #
        # 计划和解算都是纯数学（不碰硬件），所以放在走位**之前**把关：量错了就该在量错的
        # 那一眼就报出来。之前排在第 4 步（悬停之后），"物体太矮"要等臂白走一趟才报——
        # 现场实测就是这么发生的。
        plane_normal = np.asarray(look["plane"]["normal"], dtype=float)
        verdict = self._plan_and_reach(look)
        if not verdict["ok"]:
            # 规划不过关不等于"这个目标抓不了"：先换几个观察位重新看一眼再规划。
            # 现场实测（土豆在 20° 的斜坡垫上）：标称位横向差 20~26 mm、姿态偏 20°，
            # 换个更近/更正的角度后这两个数常常能掉进容差里。
            photo_reach = verdict.get("reach") or {}
            tried = [{"view": "photo", "kind": verdict.get("kind"),
                      "why": verdict.get("why"),
                      "request_id": look.get("request_id"),
                      "batch_pose": (look.get("batch") or {}).get("pose"),
                      "batch_dir": (look.get("batch") or {}).get("batch_dir"),
                      "tilt_deg": photo_reach.get("tilt_deg"),
                      "closing_offset_deg": photo_reach.get("closing_offset_deg"),
                      "verdict": photo_reach.get("verdict")}]
            won = False
            for view in self._plan_retry_views():
                try:
                    self.servo(view["joints_deg"])
                except Exception as error:        # noqa: BLE001 —— 走不过去就换下一个
                    tried.append({"view": view["label"],
                                  "why": "走不过去：%s" % error})
                    continue
                retry_look = self._look(view["label"])
                result["stages"]["look_photo"] = retry_look.get("report")
                if not retry_look["ok"]:
                    tried.append({"view": view["label"], "why": retry_look["why"]})
                    continue
                verdict = self._plan_and_reach(retry_look)
                retry_reach = verdict.get("reach") or {}
                tried.append({"view": view["label"], "kind": verdict.get("kind"),
                              "why": verdict.get("why"),
                              "request_id": retry_look.get("request_id"),
                              "tilt_deg": retry_reach.get("tilt_deg"),
                              "closing_offset_deg": retry_reach.get("closing_offset_deg"),
                              "verdict": retry_reach.get("verdict")})
                if verdict["ok"]:
                    look = retry_look
                    plane_normal = np.asarray(look["plane"]["normal"], dtype=float)
                    hover_tip = look["top_point"] + grasp.HOVER_M * plane_normal
                    result["stages"]["hover_target_m"] = np.round(hover_tip, 4).tolist()
                    log.info("规划被拒后换到 %s 重新规划成功（共试 %d 个位姿）",
                             view["label"], len(tried))
                    won = True
                    break
            result["stages"]["plan_retry"] = {"attempts": tried}
            if not won:
                self.servo(self._photo_pose())
                reasons = "；".join("%s: %s" % (item.get("view"), item.get("why"))
                                    for item in tried if item.get("why"))
                result["problems"].append(
                    "够不着：标称位和 %d 个备用观察位都没规划出合格的抓取（%s）"
                    % (len(tried) - 1, reasons))
                result["failure_kind"] = "out_of_reach"
                return result
        plan = verdict["plan"]
        reach = verdict["reach"]
        result["stages"]["plan"] = {
            "object_height_mm": plan["object_height_m"] * 1000,
            "tip_height_mm": plan["tip_height_m"] * 1000,
            "descent_mm": plan["descent_m"] * 1000,
            "grasp_tip_m": np.round(plan["grasp_tip"], 4).tolist(),
            "closing_offset_deg": reach.get("closing_offset_deg"),
            # 闭合方向上量出来的宽度。合爪那道"有没有夹到物体"的闸用它当基准——
            # 名义宽度（half_size 的 2×min）在物体歪着躺时会差好几毫米（见合爪那段）。
            "footprint_width_mm": (None if plan.get("footprint_width_m") is None
                                   else plan["footprint_width_m"] * 1000),
        }
        result["stages"]["look"] = self._look_record(look)
        result["stages"]["plan"]["problems"] = list(plan.get("problems") or [])
        result["stages"]["plan"]["hover_tip_m"] = np.round(plan["hover_tip"], 4).tolist()
        result["stages"]["reach"] = {
            "ok": reach.get("ok"),
            "why": reach.get("why"),
            "tilt_deg": reach.get("tilt_deg"),
            "closing_offset_deg": reach.get("closing_offset_deg"),
            "verdict": reach.get("verdict"),
            "tried": reach.get("tried"),
            "note": reach.get("note"),
            "validate_rejected": reach.get("validate_rejected"),
            "tolerances": {
                "lateral_tol_m": grasp.LATERAL_TOL_M,
                "along_tol_m": grasp.ALONG_TOL_M,
                "max_obliquity_deg": grasp.MAX_OBLIQUITY_DEG,
                "closing_off_plane_tol_deg": grasp.CLOSING_OFF_PLANE_TOL_DEG,
            },
        }
        if not reach["ok"]:
            result["problems"].append("够不着：" + reach.get("why", ""))
            result["failure_kind"] = "out_of_reach"
            return result
        rotation = np.asarray(reach["solved"]["rotation"], dtype=float)

        _mark("plan")

        # ---- 4. 走到悬停位，把实到的关节角记下来（第 7 步抬回这里） ----
        hover = self._walk_to_hover(hover_tip, look, plan["grasp_tip"])
        result["stages"]["hover"] = hover
        if not hover["ok"]:
            result["problems"].append("悬停这一步没走成：" + hover.get("why", ""))
            if hover.get("failure_kind"):
                result["failure_kind"] = hover["failure_kind"]
            return result
        hover_joints_deg = list(hover["joints_deg"])
        log.info("悬停到位：误差 %.1f mm，站成的姿态与这一站的目标差 %.1f°",
                 hover.get("error_mm") or 0.0, hover.get("orientation_gap_deg") or 0.0)

        # （夹爪在第 1 步去拍照位时就张开了，中途没有合过，这里不再重复开合：
        # 一次动作只做一次。）

        _mark("hover")

        # ---- 5. 下爪 ----
        # 悬停位本身就是下爪起点。从话题读回当前实到关节角作为 IK 起点，直接解抓取点；
        # 不再另外造一个高位途径点，否则同一段下降会被拆成两次独立 IK，容易在中间换分支。
        before_descend = self.client.state()["joints_deg"]
        if hasattr(self.calib, "seed"):
            self.calib.seed(before_descend)
        descend_settled = grasp.descend_settled_m(self.calib.gripper, plan.get("footprint_width_m"))
        # 再套一道上限：残差只比距离、不看方向，判据比爪尖间隙还宽时，向下偏的那部分
        # 就会被当成"可接受"（见 5.4 那段注释）。这里让判据不超过"计划离面高度 − 3 mm"，
        # 保证即使残差全部朝下，爪尖也还停在面上方至少 3 mm。
        tip_plan_m = float(plan.get("tip_height_m") or 0.0)
        if tip_plan_m > 0.0:
            descend_settled = min(descend_settled, max(0.002, tip_plan_m - 0.003))
        descend_settled_mm = descend_settled * 1000
        descend_kwargs = ({"max_joint_move_deg": DESCEND_MAX_JOINT_MOVE_DEG,
                           "settled_m": descend_settled}
                          if hasattr(self.calib, "seed") else {})
        # 先留一份这一步要用的目标姿态：下面为了后续步骤会把 rotation 换成**实到的**
        # 姿态，而日志里要拿"目标"去跟悬停站成的姿态比（见 hover_vs_target_deg）。
        descend_target_rotation = np.asarray(rotation, dtype=float).copy()
        # 2026-12-03 热修：悬停实到姿态和严格垂直目标差 8–19°，下爪硬转回严格垂直时，
        # 在 0.52 m 的边缘位置会 keep_fallback（差 112–123 mm）。下爪沿用悬停实到姿态，
        # 只做平移；倾角由悬停那一步的 HOVER_OBLIQUITY_DEG=35° 把关。
        if hover.get("actual_rotation") is not None:
            rotation = np.asarray(hover["actual_rotation"], dtype=float)
        # 下爪前先确认夹爪真的张到满开：半开的指头比物体宽不了多少，下爪时会蹭到顶面。
        # 不满就补开一次；还不行就作废（不下爪、不合爪）。前后开口都写进结果。
        _gripper_open = ensure_gripper_open(self.client, self._opening_m())
        result["stages"]["gripper_before_descend"] = _gripper_open
        log.info("下爪前夹爪开口 %.1f mm（满开目标 %.1f mm，判据 ≥ %.1f mm%s）",
                 _gripper_open["after_mm"] if _gripper_open["after_mm"] is not None
                 else _gripper_open["before_mm"],
                 _gripper_open["target_mm"], _gripper_open["min_mm"],
                 "，补开过一次" if _gripper_open["retried"] else "")
        if not _gripper_open["ok"]:
            result["stage"] = "descend"
            if _gripper_open.get("error"):
                _why = "补开时出错（%s）" % _gripper_open["error"]
            else:
                _why = "补开一次后仍是 %.1f mm" % (_gripper_open["after_mm"] or 0.0)
            result["problems"].append(
                "下爪前夹爪没完全张开（实际 %.1f mm，要求 ≥ %.1f mm；%s）："
                "夹爪可能卡住或被物体挡住；没有下爪、没有合爪，这一轮作废。"
                % (_gripper_open["before_mm"], _gripper_open["min_mm"], _why))
            return result
        # 没有 seed 的标定对象（仿真/假臂）走不了下爪的关节移动闸，退回一次走到抓取点。
        _approach_stop = APPROACH_STOP_ENABLED and hasattr(self.calib, "seed")
        if _approach_stop:
            # 悬停站到的位置才是下爪真正的起点：从这儿按**同一条**下爪判据再验一次。
            # 悬停允许 18 mm 到位误差、也可能被可达性收回，所以规划时"从解出的悬停
            # 能下爪"不等于"从实到的悬停能下爪"（2026-12-10：实到悬停偏了 23 mm，
            # 下爪解不到，细步把目标收回悬停，臂抬 111 mm 后在悬停高度合爪夹空）。
            _approach_tip = motion.approach_tip(
                plan["grasp_tip"], -plane_normal, CONTACT_COARSE_GAP_MM / 1000.0)
            _precheck = motion.descent_feasible(
                self.calib, _approach_tip, rotation,
                settled_m=descend_settled,
                max_joint_move_deg=DESCEND_MAX_JOINT_MOVE_DEG, n_starts=8)
            result["stages"]["descend_precheck"] = _precheck
            if not _precheck["ok"]:
                result["stage"] = "descend"     # 失败发生在下爪这一步，别报成 hover
                result["failure_kind"] = "out_of_reach"
                result["problems"].append(
                    "悬停到位了，但从这儿下不到物体高度（解接近点残差 %.1f mm，"
                    "可达性要收回 %.1f mm）：没有下爪、没有合爪，这一轮作废。"
                    "把物体往臂这边挪一点再试。"
                    % (_precheck["error_m"] * 1000, _precheck["pulled_m"] * 1000))
                return result
            down = motion.descend_to_approach(
                self.calib, self.servo, plan["grasp_tip"], rotation,
                direction=-np.asarray(plane_normal, dtype=float), n_starts=8,
                coarse_gap_m=CONTACT_COARSE_GAP_MM / 1000.0,
                **descend_kwargs)
        else:
            down = motion.move_tip(self.calib, self.servo, plan["grasp_tip"], rotation,
                                   rounds=2, n_starts=8, **descend_kwargs)
        descend_debug = getattr(self.calib, "last_solve_debug", None)
        state = self.client.state()
        # 后续每一步（抬起）都用**实到的那副姿态**当目标：夹爪绕工具轴 180°
        # 是对称的，下爪这一步可能在两族等价解里挑了另一族，后面再拿原来那族去要求它，
        # 就会解出"同一个夹法、整条臂绕一大圈"的动作（现场：J2 要转 110°，被闸挡住）。
        rotation = np.asarray(self.calib.flange(state["joints_deg"])[:3, :3], dtype=float)
        tip_now = np.asarray(state["tip"], dtype=float)
        result["stages"]["descend"] = {
            # error_mm 是粗段离**接近点**的误差；离计划抓取点还差多少看 tip_vs_plan_mm。
            "rounds": down["rounds"], "error_mm": (down["error_m"] or 0.0) * 1000,
            "requested_error_mm": (down.get("requested_error_m") or 0.0) * 1000,
            "reach_clamped_mm": (down.get("reach_clamped_m") or 0.0) * 1000,
            "settled_mm": descend_settled_mm,
            "tip_m": np.round(tip_now, 4).tolist(),
            "tip_height_planned_mm": plan["tip_height_m"] * 1000,
            "tip_height_actual_mm": float((tip_now - np.asarray(look["plane"]["point"], dtype=float))
                                          @ plane_normal) * 1000,
            "tip_vs_plan_mm": float(np.linalg.norm(tip_now - np.asarray(plan["grasp_tip"]))) * 1000,
            # 出问题时最要紧的两组数：**命令**的关节角是多少、求解器内部试了哪些解。
            # 之前只记了实到的关节角，"命令走了一支、实到的是另一支"这种事故查不出来
            # （现场：爪尖差 21.5 mm、合爪开口被挤到 29.6 mm，事后不知道命令发的是什么）。
            "commanded_joints_deg": [round(float(v), 2)
                                     for v in down["solved"]["joints_deg"]] if down.get("solved") else None,
            # 主解/等价解两族各自的尝试表（种子、误差、关节移动）与最终采用了哪一族。
            # 少了它，"下爪没到位"只能看出差多少毫米，看不出是"根本没解出来"还是
            # "解出来了但超出关节移动闸"——这两种的原因和改法完全不同（真踩过）。
            "descend_ik": descend_debug,
            # 悬停站成的姿态 vs 下爪这一步的目标姿态，差多少度。这两个姿态是**分别算
            # 出来的**（悬停那步自己解一套、下爪用规划那套），差得多就得让腕子在物体
            # 上方先转过去；转的幅度顶到关节移动闸上，现象正是"悬停到位、下爪一步不走"
            # （本文件 _walk_to_hover 开头记过这个坑）。之前日志里没有这个角度。
            "hover_vs_target_deg": orientation_gap_deg(
                self.calib.flange(hover_joints_deg)[:3, :3], descend_target_rotation),
            # 这一刀每一轮的完整记录（目标/命令/实到的爪尖、每轮的 IK 误差与关节移动）。
            # move_tip 一直在记，只是之前没往结果里放。
            "history": down["history"],
            # 到达信号（历史字段名 contact）：detected/track_mm/along_mm/tip_m/reason。
            # steps 严格为空——2026-12-10 起不再有 2 mm 小步下探。
            "contact": down.get("contact"),
            "contact_steps": down.get("steps"),
        }
        arrival_info = down.get("contact") or {"detected": False}   # 历史字段名，见 motion
        arrived = bool(arrival_info.get("detected"))
        _keep_fallback = (descend_debug or {}).get("selected") == "keep_fallback"
        if arrived:
            log.info("下爪到接近点（离规划点 %.1f mm），到达即终点，直接合爪",
                     arrival_info.get("track_mm", 0.0))
        elif _keep_fallback:
            log.info("下爪一步没动（keep_fallback）——从悬停够不着，不是碰到障碍")
        log.info("下爪：悬停姿态与目标姿态差 %.1f°，粗段离接近点 %.1f mm，求解分支=%s",
                 result["stages"]["descend"]["hover_vs_target_deg"],
                 (down["error_m"] or 0.0) * 1000,
                 (descend_debug or {}).get("selected", "无记录"))

        # 残差拆成"竖直"和"横向"再判（原因见上面 DESCEND_ABORT_M 的注释）：竖直差得多
        # 才是真危险，横向差几厘米只是没对正，两根指头仍骑在物体两侧。
        _tip_stop = np.asarray(self.client.state()["tip"], dtype=float)
        _err_vec = np.asarray(plan["grasp_tip"], dtype=float) - _tip_stop
        _err_vert = float(_err_vec @ plane_normal)          # >0：比计划点还高
        _err_lat = float(np.linalg.norm(_err_vec - _err_vert * plane_normal))
        result["stages"]["descend"]["error_vertical_mm"] = _err_vert * 1000.0
        result["stages"]["descend"]["error_lateral_mm"] = _err_lat * 1000.0
        _over_vert = _err_vert > DESCEND_ABORT_M
        _over_lat = _err_lat > DESCEND_LATERAL_ABORT_M
        # 停在接近点（approach-stop）打开时，"到没到"只信 descend_to_approach 的到达
        # 信号：没到就是没到，跟差多少无关。2026-12-10 的失败正是"假接触"
        # （detected=True）绕过了下面的距离闸，在悬停高度合了爪。关掉它（A/B 对照）
        # 时没有这个信号，退回按距离判。
        if not arrived and (_approach_stop or _keep_fallback or _over_vert or _over_lat):
            # 两种"没到位"要分开说，不然会把人带偏（实测被带偏过一整轮）：
            #   求解器一支都没收（keep_fallback）/ 可达性收回 → **它一步没动**，是
            #   "从这儿够不太到"，跟碰撞无关；报"被顶住了"会让人去查碰撞，方向全错。
            #   收下了、也走了、但停在半路 → 那才可能是被东西挡住。
            clamped = float(down.get("reach_clamped_m") or 0.0)
            if _keep_fallback or clamped > motion.REACH_PULL_ALLOW_M:
                why = str(down.get("why") or "").strip()
                if not why:
                    why = ("**从悬停位解不到那个接近点**（最接近的解也差 %.1f mm），"
                           "所以一步没动——不是被东西挡住"
                           % ((down.get("error_m") or 0.0) * 1000))
                # Same "out of reach" family as the plan_reach failure above: the
                # arm cannot reach the point from here, so backing the base up a
                # little is a legitimate retry.
                result["failure_kind"] = "out_of_reach"
                result["problems"].append(
                    "下爪没完成：%s。没有合爪，这一轮作废。"
                    "把物体往臂这边挪一点再试。" % why)
            elif _approach_stop:
                # 到没到只信到达信号，不再拿 15/25 mm 的距离闸冒充原因：没到接近点
                # 就是没到，差多少都可能（2026-12-10 那次差得不多，照样夹空）。
                why = str(down.get("why") or "").strip()
                detail = ("（%s）" % why) if why else (
                    "（粗段离接近点 %.1f mm）" % ((down.get("error_m") or 0.0) * 1000))
                result["problems"].append(
                    "下爪没到接近点%s：没有合爪，这一轮作废。越不过去挤过去会把物体推走。"
                    % detail)
            else:
                result["problems"].append(
                    "下爪没走到位（爪尖 3D 差 %.1f mm：竖直 %.1f mm / 横向 %.1f mm；"
                    "判据 竖直 ≤ %.0f mm、横向 ≤ %.0f mm）：解出来了、也走了，但停在半路——"
                    "越不过去挤过去会把物体推走，所以没有合爪。%s"
                    % ((down.get("error_m") or 0.0) * 1000, _err_vert * 1000,
                       _err_lat * 1000, DESCEND_ABORT_M * 1000,
                       DESCEND_LATERAL_ABORT_M * 1000,
                       ("（%s）" % down["why"]) if down.get("why") else ""))
            return result

        # ---- 5.5 横向校正已删 ----
        # 原来是下爪之后再解一次 IK、把爪尖挪到方块中心正上方（退出判据 0.3 mm）。删掉的
        # 理由：这台机器一次移动的稳态误差就是毫米级，0.3 mm 永远达不到；而真机日志实测
        # 它带来的是"原地不动"的解 + 一条 4 秒白走的移动（两次，共 8 秒）。横向残差由下爪
        # 那两刀一起吃（第二刀就是按实到爪尖的残差补的），补不齐也直接合爪。
        # 记下停住时的关节角：光看爪尖位置算不出两根指头在哪儿，得拿姿态回放模型
        # 才知道它们是不是真的骑在方块两侧（还是有一根压在顶面上）。
        result["stages"]["descend"]["joints_deg"] = [
            round(v, 2) for v in self.client.state()["joints_deg"]]

        # ---- 5.4 下爪到位后直接合爪（2026-12-03 17:06 A 方案）----
        # 原来 clear_m < MIN_TIP_CLEARANCE_M（5 mm）会沿法向抬到 7 mm，现场看到
        # “下到位 → 上移 → 合爪”；用户确认这是多余动作，去掉抬回，直接在实到位置合爪。
        # 仍记录实到离面高度；只有低于承托面时告警，不阻止合爪。
        plane_point = np.asarray(look["plane"]["point"], dtype=float)
        clear_m = float((np.asarray(self.client.state()["tip"], dtype=float) - plane_point)
                        @ plane_normal)
        result["stages"]["descend"]["clearance_before_guard_mm"] = clear_m * 1000
        if clear_m < 0.0:
            log.warning("爪尖已低于拟合承托面 %.1f mm（A 方案不抬回，直接合爪）",
                        clear_m * 1000)

        _mark("descend")

        # ---- 6. 合爪：远段大步、接近接触后小步逼近，顶住之后按实测开口加压捏住 ----
        # 判据是"开口被顶住不再跟着命令走"而不是"没合到命令值"：小步之下被顶住
        # 时实际开口只比命令高半档。但顶住不等于捏住——判停时的捏力只有 ~0.1 N，
        # 抬不起 0.47 N 的方块（实测：短抬起时方块纹丝不动留在斜面）。所以顶住之后
        # 还要加压到 CLOSE_SQUEEZE_N（见下面那段；力 = kp × 干涉量）。
        # 真机同理：接触判断靠开口停止变化，捏住靠接触后的有限加压，不追命令值到底。
        steps = []
        contact = None
        previous = None
        close_t0 = time.monotonic()
        coarse_s = fine_s = 0.0
        retry_left = 1
        # 合爪前先确认夹爪真的停在张开位：下爪那段刚发过"张开"，指头可能还在路上，
        # 这时候发合爪命令，读数还在往张开位走（实测 44.1 → 99.3 mm），第一条命令
        # 会被这段余程骗过去。等它停稳再合，第一条命令才真的作用在指头上。
        open_at_start = None
        try:
            open_at_start = float(self.client.state()["gripper_m"])
            self.client.gripper_settle(open_at_start, timeout_s=3.0)
            open_at_start = float(self.client.state()["gripper_m"])
        except Exception as error:                     # noqa: BLE001 —— 等不到就照常往下走
            open_at_start = None
            result["problems"].append("合爪前等张开位停住没成（%s: %s），照常继续"
                                      % (type(error).__name__, error))
        for opening in CLOSE_COARSE_OPENINGS_M:
            step_t0 = time.monotonic()
            actual = self.client.gripper(opening)
            # 指头一动没动、还贴在刚开始的张开位：不是被顶住，是这条命令没被执行
            # （实测新启动后第一条合爪命令会被吞：同一条命令再发一次就落到 44.1 mm）。
            if (retry_left > 0 and open_at_start is not None
                    and actual >= open_at_start - CLOSE_STARTED_TOL_M):
                retry_left -= 1
                log.info("合爪：第一条命令下去指头没动（仍在 %.1f mm），重发一次",
                         actual * 1000)
                actual = self.client.gripper(opening)
            step_s = time.monotonic() - step_t0
            coarse_s += step_s
            steps.append({"commanded_mm": opening * 1000, "actual_mm": actual * 1000,
                          "s": round(step_s, 2)})
            previous = actual
            # 位置控制的夹爪合不到命令位 = 被物体顶住，一步就能判定，不必等 6 秒超时
            # （原来 42.5 / 42 那两步各耗满 6 秒，合爪 12.8 秒里有 12 秒是这么空等的）。
            # 但要先确认指头确实从张开位闭合过，否则是命令没生效，不能当成接触。
            if (open_at_start is not None
                    and actual - opening > CLOSE_BLOCKED_TOL_M
                    and actual < open_at_start - CLOSE_STARTED_TOL_M):
                contact = steps[-1]                    # 没合到命令位 = 被物体顶住
                break
        opening = CLOSE_COARSE_OPENINGS_M[-1]
        while opening > CLOSE_FINE_LIMIT_M and contact is None:
            opening -= CLOSE_FINE_STEP_M
            # may_be_blocked：细步就是逼近接触的，**越接近动得越少**——最后那一步实测
            # 只动了 0.17 mm，低于"动过"的门槛（0.2 mm），于是判据永远不成立、耗满
            # 6 秒超时。合爪 9.6 秒里这一个坑占了 6 秒。
            step_t0 = time.monotonic()
            actual = self.client.gripper(opening, may_be_blocked=True)
            step_s = time.monotonic() - step_t0
            fine_s += step_s
            steps.append({"commanded_mm": opening * 1000, "actual_mm": actual * 1000,
                          "s": round(step_s, 2)})
            if previous is not None and actual >= previous - CLOSE_BLOCKED_TOL_M:
                contact = steps[-1]
            else:
                previous = actual
        # 顶住 ≠ 夹住：开口停在比物体宽出一大截的地方，说明指头根本没贴到物体上
        # （骑在方块边上、或先撞上别的），这时挤压是白压、抬起是抬空手——现场看着
        # 就是"夹具没闭合"。尺寸对不上就到此为止，如实报出来。
        # 闭合方向上物体的**实际**宽度：优先用规划那一步量出来的那个（把检测框的四角打到
        # 承托面上、量闭合方向的跨度，见视觉服务 grasp_geometry 的 image_geometry），
        # 量不到才退回名义宽度。
        #
        # 为什么不能用名义宽度：它默认"物体与承托面平行"。方块平躺在斜坡上时这正好成立，
        # 所以一直没暴露；物体一歪前提就破了——实测方块倾 11.3° 时，闭合方向的真实宽度是
        # **46.6 mm**，名义值只有 40 mm，于是**一次正确的夹持被判成"宽出 5.3 mm、没夹到
        # 物体上"整轮作废**（现场就是这么抓失败的）。而那个估计是偏大的（框打到平面上会
        # 比实物略长），方向上正好保守。
        footprint_m = plan.get("footprint_width_m")
        if footprint_m:
            held_width_mm = float(footprint_m) * 1000.0
        else:
            held_width_mm = 2.0 * float(min(target["half_size"][0],
                                            target["half_size"][1])) * 1000.0
        # 开口比"测得的物体宽度"宽出一截时只记一笔，不据此判死：这个宽度是视觉估的，
        # 圆物/斜放会偏小（2026-11-19 16:46 胡萝卜测得 44.5、真夹在 51.1；
        # 方块倾 11.3° 时真实 46.6、名义 40）。空不空只看最终开口，见合爪末尾。
        suspect_gap_mm = None
        if contact is not None and contact["actual_mm"] - held_width_mm > CLOSE_CONTACT_MAX_GAP_MM:
            suspect_gap_mm = contact["actual_mm"] - held_width_mm
            result["problems"].append(
                "夹爪在 %.1f mm 就被顶住了，比测得物体宽度 %.0f mm 宽出 %.1f mm——"
                "可能是真夹住但宽度估小了（圆物/斜放常见），也可能是指头骑在边上。"
                "判空只看最终开口：低于 %.0f mm 才算空夹。"
                % (contact["actual_mm"], held_width_mm, suspect_gap_mm,
                   CLOSE_EMPTY_OPENING_MM))
        # 顶住之后加压捏住：命令 = **当前实际开口 − 干涉量**，反复压到指头真落在物体上。
        #
        # 为什么盯"实际"而不是把命令往下数：接触可能是在离物体还有几毫米的地方顶住的
        # （指头别住了角、或先碰到别的东西），那一刻按命令数出来的干涉是虚的。指头后来
        # 落到物体上时，力只剩"物体宽度与命令之差"。实测坡度 0°：卡在 44.9 mm 判成接触、
        # 命令压到 38.5，指头后来落到方块上（40.8），捏力只有 0.45 N——回位途中方块滑掉了；
        # 对照坡度 48.7°：接触就在 41.8（贴着宽度），同样压到 38.5，指头真在方块上，
        # 1.2 N，一路拿得住。所以每次按实测值重压；指头落到位的那一轮，力自然就是
        # kp × 干涉量。压不动就说明指间是空的，rounds 用完了就如实记下来。
        interference_mm = CLOSE_SQUEEZE_N / GRIPPER_KP * 1000.0
        squeeze_s = settle_s = 0.0
        for _ in range(SQUEEZE_ROUNDS):
            if contact is None:
                break
            settled_mm = steps[-1]["actual_mm"]
            if settled_mm - steps[-1]["commanded_mm"] >= interference_mm:
                break                                # 已经压到位，不用再压
            command_mm = settled_mm - interference_mm
            # may_be_blocked：这几步就是要压在方块上，指头被顶住不动是正常的
            step_t0 = time.monotonic()
            actual = self.client.gripper(command_mm / 1000.0, may_be_blocked=True)
            squeeze_s += time.monotonic() - step_t0
            steps.append({"commanded_mm": command_mm, "actual_mm": actual * 1000,
                          "s": round(time.monotonic() - step_t0, 2)})
        # 压完之后再等一次"真的不动了"，然后才允许抬起：合爪没闭拢就走抬起，指头会在
        # 抬起途中才夹到方块，夹到那一下随即滑脱（现场症状：下爪时夹具没闭拢、边抬边闭）。
        # 等停之后读数才是稳的，捏力也才估得准。
        if contact is not None:
            settle_t0 = time.monotonic()
            settled_mm = self.client.gripper_settle(steps[-1]["commanded_mm"] / 1000.0)
            settle_s = time.monotonic() - settle_t0
            steps.append({"commanded_mm": steps[-1]["commanded_mm"],
                          "actual_mm": settled_mm * 1000, "settled": True})
        # 判空只看最终开口（2026-12-04 起）：夹着物体时开口至少是物体宽度，不会小于
        # 2 cm；反过来合到 2 cm 以下就说明指间是空的。上一版"挤压位移 >2 mm 判空"在
        # 48.2 → 46.2 mm 这种真夹住的轮次会误判（位移恰好 2.0，浮点后是 2.000000000000007）。
        final_mm = steps[-1]["actual_mm"] if steps else 0.0
        if final_mm < CLOSE_EMPTY_OPENING_MM:
            result["problems"].append(
                "夹爪闭合到 %.1f mm（低于 %.0f mm），指间是空的，"
                "这一轮没夹到物体，不抬空手。"
                % (final_mm, CLOSE_EMPTY_OPENING_MM))
            result["stages"]["close"] = {
                "steps": steps, "contact": contact,
                "open_at_start_mm": (None if open_at_start is None
                                     else round(open_at_start * 1000.0, 1)),
                "final_opening_mm": final_mm,
                "contact_wider_than_object_mm": suspect_gap_mm,
                "timing_s": {"coarse": round(coarse_s, 2),
                             "fine": round(fine_s, 2),
                             "squeeze": round(squeeze_s, 2),
                             "settle": round(settle_s, 2),
                             "total": round(time.monotonic() - close_t0, 2)},
                "empty": True}
            return result

        # 捏力按最后一次"实际 − 命令"估（kp × 干涉量，两指合计；顶住时位置伺服的力就是它）。
        # 实测 0.34 N 抬不起方块、1.68 N 抬得起——这个数直接决定拿不拿得住，
        # 落进结果里，下次"抬起来半路掉了"不用再回放。
        pinch_n = GRIPPER_KP * max(0.0, steps[-1]["actual_mm"] - steps[-1]["commanded_mm"]) / 1000.0
        result["stages"]["close"] = {"steps": steps, "contact": contact,
                                     "open_at_start_mm": (None if open_at_start is None
                                                          else round(open_at_start * 1000.0, 1)),
                                     "final_opening_mm": steps[-1]["actual_mm"],
                                     # 合爪各段耗时：粗步/细步/加压/等稳分别是多少。
                                     # 这一段以前 12.8 s 里 12 s 是两次 6 秒超时空等
                                     # （粗步被顶住、moved 永远为假），现在粗步也带
                                     # may_be_blocked，正常情况下应该 3–6 s。
                                     "timing_s": {"coarse": round(coarse_s, 2),
                                                  "fine": round(fine_s, 2),
                                                  "squeeze": round(squeeze_s, 2),
                                                  "settle": round(settle_s, 2),
                                                  "total": round(time.monotonic() - close_t0, 2)},
                                     "pinch_n": pinch_n,
                                     # 接触时开口比物体宽度大出多少：大了就是根本没贴上物体
                                     # （坡度 0° 那轮差 4.9 mm，抬到半路掉了）
                                     "contact_wider_than_object_mm": (
                                         (contact or {}).get("actual_mm", 0.0)
                                         - 2.0 * float(min(target["half_size"][0],
                                                           target["half_size"][1])) * 1000.0)
                                     if contact else None}

        _mark("close")

        # ---- 7. 抬起 = 走回悬停位（用第 3 步记下的那组关节角走关节空间） ----
        # 关节空间直走：同一个位置、同一段直线，腕子不会为了换一支解绕远。悬停位是
        # 第 3 步实到的那副姿势，所以这一趟就是把夹着的方块沿原路抬回去。
        lift_state = self.client.state()
        lift_joints = self.servo(hover_joints_deg)
        state = self.client.state()
        lift_tip = np.asarray(state["tip"], dtype=float)
        # 判据用**关节角**，不用爪尖距离：这一步是关节空间直走，能做到的精度就是伺服的
        # 重复性（到位判据 1.0°，实测残差 ≤0.95°/关节）；换算成爪尖距离会被臂长放大到
        # 五六毫米（1° × 0.35 m），拿闭环解 IK 的 1.5 mm 去卡它只会一路假报警——
        # 方块明明夹着、也抬起来了，却报"没回到悬停位"。爪尖距离照记，当参考。
        lift_error_mm = float(np.linalg.norm(lift_tip - np.asarray(hover_tip, dtype=float)))
        lift_error_deg = float(np.max(np.abs(
            np.asarray(lift_joints, dtype=float) - np.asarray(hover_joints_deg, dtype=float))))
        # 夹住要有两条证据：指间卡着东西，且方块真的跟着升起来了（话题位姿沿法线
        # 升高 > 5 mm）。光看开口会误报——方块挤脱了，指间一样有空隙。
        # 开口的门槛按**物体宽度**算：取两个水平半宽里小的那个，因为细长物体是横着
        # 夹的（用大的那个会永远判不过）。
        # "夹住了"的证据：有物体位姿源（仿真）时看方块有没有跟着升起来；真机没有那个源，
        # 客户端可以自己给判据（client.holding()，真机那份是"指头没合到命令位"）——
        # 给了就优先用它，返回 None 表示它也说不准、退回原判据。
        holding = getattr(self.client, "holding", None)
        holding_now = None
        if holding is not None:
            try:
                holding_now = holding()
            except Exception as error:                    # noqa: BLE001 —— 判据坏了不该拖垮整轮
                result["problems"].append("夹住判据出错（%s: %s），退回原判据"
                                          % (type(error).__name__, error))
        result["stages"]["lift"] = {
            "target_m": np.round(hover_tip, 4).tolist(),
            "tip_m": np.round(lift_tip, 4).tolist(),
            "error_mm": lift_error_mm * 1000,                     # 参考：爪尖差多少
            "error_deg": lift_error_deg,                          # 判据：关节角差多少
            "joints_deg": [round(float(v), 2) for v in lift_joints],
            # 判据只有一条：client.holding()（按"指头没合到命令位"判断）。原来还有一条
            # "物体跟着升起来了"，那要物体位姿源——真机没有，删了。
            "grabbed": bool(holding_now),
            "holding_evidence": "client.holding()" if holding_now is not None else "物体位姿",

            "gripper_opening_mm": state["gripper_m"] * 1000,
        }
        if lift_error_deg > LIFT_MAX_ANGLE_ERROR_DEG:
            result["problems"].append(
                "抬起没回到悬停位（关节角差 %.2f°，判据 %.1f°）：夹着方块走关节空间都偏这么多。"
                % (lift_error_deg, LIFT_MAX_ANGLE_ERROR_DEG))

        _mark("lift")

        # ---- 8. 回位：送回 home（全零，方块仍握在手里） ----
        # 原来送回"抓取开始时的姿态"；起手若在拍照/悬停位，夹着东西举在外面重心不稳。
        # 统一回全零的 home 位，把负载收回机体附近。仍走关节空间（client.move_joints
        # 3 度一步插值），避免腕部大角度直线路径把指间的物体扫出去。
        home_target = list(self.home_joints_deg)
        home_joints = np.asarray(self.servo(home_target), dtype=float)
        after = self.client.state()
        # 方块还在不在手里，看它离**爪尖**多远。只看夹爪开口会误报——方块挤脱了，
        # 指间一样留着空隙（第 7 步的 grabbed 就是为这个才要两条证据）。
        still_held = bool(holding_now)
        result["stages"]["return_home"] = {
            "target_deg": [round(float(v), 2) for v in home_target],
            "actual_deg": [round(v, 2) for v in home_joints],
            "error_deg": float(np.max(np.abs(
                home_joints - np.asarray(home_target, dtype=float)))),
            "still_held": still_held,
            "gripper_opening_mm": after["gripper_m"] * 1000,
        }
        if result["stages"]["lift"]["grabbed"] and not still_held:
            result["problems"].append("回初始位途中方块掉了（client.holding() 说不在了）")
        _mark("home")
        result["stages"]["timings_s"] = timings
        log.info("抓取分步耗时（s）：%s；合计 %.1f s",
                 "，".join("%s %.1f" % item for item in timings.items()),
                 sum(timings.values()))

        # ---- 一致性：两路独立来源对同一物理量 ----
        result["consistency"] = self._consistency(state, look)
        # 成不成，**只看方块有没有真的进到指间并离开斜面**——那才是这件事的目标。
        # 下爪那一步的收敛判据（爪尖到目标 ≤1.5 mm）是精度指标，报出去，
        # 不拿来否决整轮：真偏到抓不着时，夹住那条本身就会是 False。
        grabbed = result["stages"]["lift"]["grabbed"]
        if result.get("dry_run"):
            # 演练模式：指间本来就没有东西，`grabbed` 必然 False——那不代表动作没做完。
            # 这里如实标记，并让调用方（pilot/TUI）看到"演练完成"而不是"抓失败"，
            # 免得它反复重试一个空桌子。
            result["ok"] = True
            result["problems"].append(
                "演练模式（dry-run）：没有真物体，动作链已完整走完"
                "（规划→悬停→下爪→合爪→抬起→回位）；「夹住 False」是预期结果。")
        else:
            result["ok"] = bool(grabbed)
            if not result["ok"]:
                result["problems"].append("这一轮没抓起来（下爪 %s / 夹住 %s）"
                                          % (down["ok"], grabbed))
            elif not down["ok"]:
                result["problems"].append(
                    "方块夹起来了，但下爪那一步没走到计划位（差 %.1f mm，判据 %.1f mm）"
                    "——这一轮动作不干净，结果仍算夹住。"
                    % ((down["error_m"] or 0.0) * 1000, descend_settled * 1000))
        self._write_run_artifacts(result)
        return result

    # ---------- 内部 ----------

    def _nearest_roll_equivalent(self, target_joints_deg) -> list:
        """回位的目标角里，把腕子的滚转（J6）换成"离现在最近的那一支"。

        这副夹爪绕接近轴是 180° 对称的：滚 180° 是**同一个夹法**（两指互换），所以 J6 有
        一族等价目标角（±180° 的整数倍）。取近的那支，回程里腕子就少转一整圈——现场：
        抓到手之后夹着方块转了两圈半（起手 J6=-126°、抓取后 J6=+154°，近的那边 -206°
        出了 ±179.9° 的限位，只能绕远 280°），方块差点被甩掉。
        """
        target = np.asarray(target_joints_deg, dtype=float).copy()
        if not hasattr(self.calib, "joint_limits_deg"):
            return target.tolist()               # 真机那份拿不到限位，原样交回
        limits = self.calib.joint_limits_deg()
        current = np.asarray(self.client.state()["joints_deg"], dtype=float)
        best = target
        for turn in (-2, -1, 1, 2):
            candidate = target.copy()
            candidate[5] += 180.0 * turn
            if any(candidate[i] < limits[i][0] or candidate[i] > limits[i][1]
                   for i in range(len(candidate))):
                continue
            if float(np.max(np.abs(candidate - current))) < float(np.max(np.abs(best - current))):
                best = candidate
        return best.tolist()

    def _consistency(self, state, look: dict) -> dict:
        """两路独立来源对同一物理量：**法兰位姿**。

        - 一路：/arm/end_pose（臂自己报的法兰位姿）加 tip_in_flange 推出来。
        - 另一路：/arm/joint_states_single 的关节角，按**标定链**做正解再推出来。

        两个话题独立、计算路径也不同。**这一项是真机上线时唯一能对上的对照**——它量的是
        "臂以为自己在哪" 和 "我们按标定算出来它在哪" 差多少。差值大就是在说：标定跟臂的
        名义运动学对不上（实测撞到过 17.6 mm，爪子整片偏出去、40 mm 的方块夹空）。

        物体那半删了：真机没有 /sim/objects，没有第二个来源可比。
        """
        flange_from_topic = self.to_base @ np.asarray(state["end_pose_world"], dtype=float)
        tip_from_end_pose = (flange_from_topic[:3, 3]
                             + flange_from_topic[:3, :3] @ self.calib.tip_in_flange)
        tip_from_joints = self.calib.tip(self.calib.flange(state["joints_deg"]))
        return {
            "end_pose_topic_m": np.round(state["end_pose_world"][:3, 3], 4).tolist(),
            "tip_from_end_pose_m": np.round(tip_from_end_pose, 4).tolist(),
            "tip_from_joints_m": np.round(tip_from_joints, 4).tolist(),
            "tip_sources_agree_mm": float(
                np.linalg.norm(tip_from_end_pose - tip_from_joints)) * 1000,
            "object_top_from_depth_m": np.round(np.asarray(look["top_point"]), 4).tolist(),
        }

    def _write_json(self, name: str, data: dict) -> None:
        if self.out_dir is None:
            return
        path = self.out_dir / name
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_default),
                        encoding="utf-8")

    def _look_record(self, look: dict) -> dict:
        """把某一"眼"的基座系几何单独整理成一份，便于和批次帧对上。"""
        try:
            return {
                "request_id": look.get("request_id"),
                "bbox": [float(v) for v in look["obb"]["bbox"]],
                "camera_base": np.round(np.asarray(look["camera_base"], dtype=float), 6).tolist(),
                "top_point_m": np.round(np.asarray(look["top_point"], dtype=float), 6).tolist(),
                "plane": {"point": np.round(np.asarray(look["plane"]["point"],
                                                    dtype=float), 6).tolist(),
                          "normal": np.round(np.asarray(look["plane"]["normal"],
                                                       dtype=float), 6).tolist()},
                "long_axis": np.round(np.asarray(look["long_axis"], dtype=float), 6).tolist(),
                "closing": np.round(np.asarray(look["closing"], dtype=float), 6).tolist(),
                "footprint_width_mm": look.get("footprint_width"),
                "report": look.get("report"),
            }
        except Exception as error:                 # noqa: BLE001 —— 记录失败不影响抓取
            return {"error": "%s: %s" % (type(error).__name__, error)}

    def _write_run_artifacts(self, result: dict) -> None:
        """写本轮的可复核证据：固定的最新三份 + 一份按时间留存的 run 目录。

        原始帧不在这儿落了：帧在视觉服务那边（批量观察的图/深度/框/选中结果在
        `batches/<时间>-<id>/`，单次观察在 `logs/<request_id>/`）。技能这边
        `runs/<时间>-<id>/` 放这一轮的 state / 视觉诊断 / result / 批次摘要，
        用于复盘"我们看到了什么、选了哪张、怎么决策的"。
        """
        if self.out_dir is None:
            return
        self._write_json("request_state.json", self._capture.get("state", {}))
        self._write_json("detector.json", self._capture.get("detector") or {})
        self._write_json("result.json", result)
        try:
            run_dir = getattr(self, "_run_dir", None)
            if run_dir is None:
                started = self._run_started or time.time()
                stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(started))
                run_dir = self.out_dir / "runs" / ("%s-%09d"
                                                   % (stamp, time.time_ns() % 1_000_000_000))
                self._run_dir = run_dir
            run_dir.mkdir(parents=True, exist_ok=True)
            for name in ("request_state.json", "detector.json", "result.json"):
                (run_dir / name).write_text((self.out_dir / name).read_text(encoding="utf-8"),
                                            encoding="utf-8")
            stages = result.get("stages") or {}
            summary = {
                "look_batch": stages.get("look_batch"),
                "look_reaim_plan": stages.get("look_reaim_plan"),
                "look_reaim": stages.get("look_reaim"),
                "observe_scan": stages.get("observe_scan"),
                "look": stages.get("look"),
                "photo": stages.get("photo"),
                "plan": stages.get("plan"),
                "reach": stages.get("reach"),
                "plan_retry": stages.get("plan_retry"),
                "failure_kind": result.get("failure_kind"),
                "problems": result.get("problems"),
            }
            (run_dir / "batch.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
                encoding="utf-8")
            log.info("本轮现场留存：%s", run_dir)
        except Exception as error:                 # noqa: BLE001 —— 留存失败不影响抓取
            log.warning("本轮现场留存失败：%s: %s", type(error).__name__, error)

    def _mark_stage(self, name: str) -> None:
        """打一个阶段时间点（"一轮的时间去哪了"看这个）。"""
        if self.out_dir is None:
            return
        if self._t0 is None:
            self._t0 = time.monotonic()
        elapsed = time.monotonic() - self._t0
        self._timings.append((name, round(elapsed, 2)))
        print("  [阶段] %-16s 累计 %6.1f s" % (name, elapsed), flush=True)

def _state_snapshot(state: dict) -> dict:
    """`client.state()` 里的 numpy 数组转成可落盘的普通类型；键原样保留。"""
    record = {}
    for key, value in (state or {}).items():
        if isinstance(value, np.ndarray):
            record[key] = np.round(value, 6).tolist()
        elif isinstance(value, np.bool_):
            record[key] = bool(value)
        elif isinstance(value, (np.floating, np.integer)):
            record[key] = value.item()
        else:
            record[key] = value
    return record


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


