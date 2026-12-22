# Description: 把计划变成动作：挑一个腕关节够得着的闭合方向，解 IK，然后走下去。
#
# 这里只用到 calib 对象的 solve / flange / tip（有 seed 的还会用它把 IK 起点更新到
# 实到的关节角），所以真机和仿真共用同一份代码——真机那份在 calib_io.Calibration，
# 仿真那份在 sim/kinematics.SimCalibration。
#
# 为什么要有"挑闭合方向"这一步：物体长轴定出的首选方向，腕关节不一定转得到。绕接近轴换
# 闭合方向等价于换手腕转角，J5/J6 的限位直接卡在这上面。实测同一个目标、同样竖直朝下，
# 有的转角 0 mm 到位，有的差 20 mm 以上。所以按"离首选多近"从近到远逐个试，够得着就用，
# 并把实际偏离记下来（偏得多了就是斜着夹，抓不稳）。
import numpy as np

import grasp

# 挑方向时的步长与最大偏离
CLOSING_STEP_DEG = 30.0
# 闭合方向**不搜索**——只对准短轴（等价于"垂直于物体长轴"）。理由是第一性的：
# 夹爪绕工具轴是 360° 的，转腕子只改手指朝哪边合，**不改爪尖在哪**（前提：爪尖在工具轴上，
# 见标定那一步——以前它偏轴 10 mm，转腕子会挪爪尖，才把"方向"和"够不够得着"搅在一起，
# 于是这里长出一套"绕着短轴左右试方向"的搜索）。方向是方向，够不够得着是位置的事，
# 分开之后：悬停和下爪都对准短轴 → 姿态一致 → 下爪路上不需要转腕子 →
# 也不会再被"物体上方不许大幅转动"那条闸拦住。
# 真要站不到那个腕角（关节限位卡住），就该如实报"够不着"，而不是悄悄歪着夹。
CLOSING_LIMIT_DEG = 0.0
# 但首选之后紧跟它的 180° 翻转：两指对称，闭合线还是同一条，贴的仍是短轴——**不是**换方向，
# 只是腕关节的解完全不同。首选方向被 J5/J6 限位卡住、解出来偏得离谱时，翻过来往往正正好
# （实测同一位姿：首选横向差 42 mm、姿态偏 19°，翻转后 0.3 mm、0.0°）。
CLOSING_FLIP_DEG = 180.0
TILT_STEPS_DEG = (0.0, 5.0, 10.0, 20.0, 30.0, 45.0)

# 爪尖到位判据：实际停的地方离目标不能超过这么多（三维直线距离，米）。
# 比计划侧允许的横向容差（grasp.LATERAL_TOL_M，5 mm）严，两个量测的不是一回事：
# 这个量"有没有走到命令的位置"，那个量"这个位置还能不能夹住"。
MOVE_TOLERANCE_M = 0.0015


def plan_reach(calib, plan, tilt_limit_deg: float = 0.0,
               step_deg: float = CLOSING_STEP_DEG, n_starts: int = 12,
               validate=None, closing_tol_deg=None,
               lateral_tol_m=None, along_tol_m=None) -> dict:
    """给计划找一个腕关节到得了的位姿。

    先按首选姿态（严格垂直于平面）试各个闭合方向，够不着就往"朝着基座放斜"的方向逐档放，
    每档再试一遍闭合方向。放斜多少算够得着由调用方定：

    - 抓取那一刻：`tilt_limit_deg=0`，姿态偏差只能落在 grasp 那套限值里（默认 12°）。
    - 悬停/路过：可以放宽，悬停只是路过，倾斜不影响抓取质量。

    validate: 可选的加试，`validate(solved) -> bool`。站得住还不够时用——悬停位除了
        自己够得着，还得能从那儿下爪（两支臂型不同的话，下爪要整条臂重排 100°）。
        返回假就继续试下一个闭合方向。

    Returns:
        {"ok", "closing", "closing_offset_deg", "approach", "tilt_deg", "solved",
         "verdict", "tried"}；够不着时 `why` 写原因。
    """
    if not plan["ok"]:
        return {"ok": False, "why": "计划本身没通过：" + "；".join(plan["problems"]),
                "closing": plan["closing"], "closing_offset_deg": 0.0, "tilt_deg": 0.0,
                "approach": plan["approach"], "solved": None, "verdict": None, "tried": []}

    target = np.asarray(plan["grasp_tip"], dtype=float)
    tried = []
    best = None
    validate_rejected = 0        # 站得住、但加试没过的候选数（调用方好据此说清原因）
    for tilt in [t for t in TILT_STEPS_DEG if t <= tilt_limit_deg] or [0.0]:
        # 放斜有两个方向：朝基座仰、朝外倾。哪个方向有用取决于目标远离还是靠近底座——
        # 朝基座仰等于把腕往外送，目标本来就在近处时反而更够不着。两个都试。
        signs = (0,) if tilt == 0 else (1, -1)
        for sign in signs:
            approach = _tilted_approach(plan, tilt, sign)
            closings = list(grasp.candidate_closings({**plan, "approach": approach.tolist()},
                                                     step_deg, CLOSING_LIMIT_DEG))
            closings += [(-closing, CLOSING_FLIP_DEG) for closing, _ in closings]
            for closing, offset in closings:
                candidate = grasp.rotation_from_axes(approach, closing)
                solved = calib.solve(target, candidate, n_starts=n_starts)
                if not solved.get("ok", False):
                    tried.append({"tilt_deg": tilt, "tilt_sign": sign, "offset_deg": offset,
                                  "why": solved.get("message", "")})
                    continue
                verdict = grasp.evaluate_reach(
                    plan, solved, max_obliquity_deg=tilt_limit_deg or grasp.MAX_OBLIQUITY_DEG,
                    **({} if closing_tol_deg is None else {"closing_tol_deg": closing_tol_deg}),
                    lateral_tol_m=lateral_tol_m, along_tol_m=along_tol_m)
                tried.append({"tilt_deg": tilt, "tilt_sign": sign, "offset_deg": offset,
                              "position_error_m": solved["position_error_m"],
                              "obliquity_deg": verdict["obliquity_deg"],
                              "lateral_miss_m": verdict["lateral_miss_m"]})
                score = (verdict["lateral_miss_m"] / grasp.LATERAL_TOL_M
                         + abs(verdict["along_miss_m"]) / grasp.ALONG_TOL_M
                         + tilt / 45.0)          # 方向不参与打分：两个候选的闭合线是同一条
                if best is None or score < best[0]:
                    best = (score, closing, offset, approach, tilt, sign, solved, verdict)
                if verdict["ok"]:
                    if validate is None or validate(solved):
                        # 只要有一个候选过关就停：候选是按"离首选多近"排好序的，先过的就是最贴的。
                        # 不这样，一个够得着的位姿也要把这一档的 12 个闭合方向全试完（实测 173 s）。
                        break
                    validate_rejected += 1
        if best is not None and best[7]["ok"] and best[4] == tilt:
            break                       # 这一档已经够得着了，不再往更斜的档试
    if best is None:
        return {"ok": False, "why": "各个方向都解不出 IK。", "closing": plan["closing"],
                "closing_offset_deg": 0.0, "tilt_deg": 0.0, "approach": plan["approach"],
                "solved": None, "verdict": None, "tried": tried}
    _, closing, offset, approach, tilt, sign, solved, verdict = best
    result = {"ok": verdict["ok"], "closing": closing.tolist(), "closing_offset_deg": offset,
              "approach": approach.tolist(), "tilt_deg": tilt, "tilt_sign": sign,
              "solved": solved, "verdict": verdict, "tried": tried,
              "validate_rejected": validate_rejected}
    if not verdict["ok"]:
        result["why"] = "；".join(verdict["reasons"])
    else:
        notes = []
        if offset >= CLOSING_FLIP_DEG:
            notes.append("夹爪绕接近轴翻转了 180°（闭合线不变，首选方向腕关节转不到）")
        elif offset:
            notes.append("闭合方向绕接近轴偏了 %.0f°（首选方向腕关节转不到）" % offset)
        if tilt:
            notes.append("工具轴%s放斜 %.0f°（严格垂直于平面够不着，这一档才到位）"
                         % ("朝基座" if sign > 0 else "朝外", tilt))
        if notes:
            result["note"] = "；".join(notes) + "。"
    return result



# ---- 够不着就把目标拉回可达点 ----
# 为什么要它：目标点在最远工作区边缘时，数值 IK 收敛到边界解、残差 15 mm 左右，
# 而悬停判据是 18 mm——差一点点就一步不走，整轮 pick 直接失败（实测 0.591 m 处
# 残差 15 mm，臂其实已经伸到极限）。把目标沿"命令点→解出的爪尖"方向缩回到可达点，
# 再解一次，就能以"略微收回来"的悬停继续下爪——物体仍在爪下，不改变抓取几何。
REACH_CLAMP_M = 0.002
REACH_CLAMP_MAX_PULL_M = 0.08
REACH_CLAMP_ITERS = 4


def clamp_reachable(calib, target_tip, rotation, n_starts: int = 12, solve_kwargs=None):
    """把目标收到 IK 真能到的位置；能到就原样返回。

    够不着时返回收回后的目标和收回量。keep_fallback（解出来的是种子本身，不是最近
    可达点）不参与收回：那种"tip"就是臂现在的位置，往它收等于把目标拉回原地。
    """
    solve_kwargs = dict(solve_kwargs or {})
    command = np.asarray(target_tip, dtype=float).copy()
    pulled = 0.0
    solved = None
    for _ in range(REACH_CLAMP_ITERS):
        solved = calib.solve(command, rotation, n_starts=n_starts, **solve_kwargs)
        err = float(solved.get("position_error_m") or 0.0)
        if solved.get("ok", False) and err <= REACH_CLAMP_M:
            break
        # keep_fallback 交回的"tip"是种子的位置，不是最近可达点：再往它收就是
        # 把目标拉回原地（下爪时表现为往上抬）。这里直接停手，让调用方看到够不着。
        debug = getattr(calib, "last_solve_debug", None)
        if isinstance(debug, dict) and debug.get("selected") == "keep_fallback":
            break
        tip = np.asarray(solved.get("tip") or [], dtype=float)
        if tip.size != 3:
            break
        step = command - tip
        norm = float(np.linalg.norm(step))
        if norm < 1e-6 or pulled >= REACH_CLAMP_MAX_PULL_M:
            break
        adjust = min(norm, max(err, REACH_CLAMP_M))
        command = command - step / norm * adjust
        pulled += adjust
    return command, pulled, solved


def move_tip(calib, move, target_tip, rotation, rounds: int = 3,
             tolerance_m: float = MOVE_TOLERANCE_M, n_starts: int = 12,
             max_joint_move_deg: float | None = None,
             settled_m: float | None = None) -> dict:
    """把爪尖送到指定位置：解 IK → 走过去 → 量实际停在哪儿 → 差了再补一刀。

    为什么要补：位置伺服有稳态误差。仿真实测命令 J5=49.13°，实际停在 50.84°，
    1.7° 在 0.3 m 外就是 11 mm——算法算得再准，那 11 mm 也照样落不到物体上。
    于是走完读一次关节角（臂自己报的那份），把残差加到下一次的目标上再走一遍。

    Args:
        calib: 有 solve / flange / tip 的标定对象（真机、仿真同一接口）；有 seed 的
            时候，每次移动后用它把 IK 起点更新成实到的关节角。
        move: 回调 `move(joints_deg) -> 实际关节角（度）`；真机是 arm.move_joints + arm.joints()，
            仿真是设执行器 + 等它稳住 + 读回来。
        target_tip: 爪尖目标位置（基座系，米）。
        rotation: 目标姿态 3x3。
        max_joint_move_deg: 只认"关节没走超过这个角度"的解，透传给 calib.solve；
            目前只有仿真那份（SimCalibration.solve）支持，真机那份传了会报错。

    Returns:
        {"ok", "rounds", "error_m", "requested_error_m", "reach_clamped_m",
         "history", "solved", "joints_deg"}。`error_m`/`ok` 是相对**可达性收回后的
        点**的（收回是故意的设计）；到请求点还差多少看 `requested_error_m`。
    """
    requested = np.asarray(target_tip, dtype=float)
    target = requested.copy()
    command = target.copy()
    history = []
    solved = None
    solve_kwargs = {}
    if max_joint_move_deg is not None:
        solve_kwargs["max_joint_move_deg"] = max_joint_move_deg
    if settled_m is not None:
        solve_kwargs["settled_m"] = settled_m
    target, clamped_m, _pre = clamp_reachable(calib, target, rotation,
                                             n_starts=n_starts, solve_kwargs=solve_kwargs)
    if clamped_m > REACH_CLAMP_M:
        command = target.copy()
    for round_index in range(max(1, rounds)):
        solved = calib.solve(command, rotation, n_starts=n_starts, **solve_kwargs)
        solve_debug = getattr(calib, "last_solve_debug", None)
        if not solved.get("ok", False):
            return {"ok": False, "rounds": round_index, "error_m": None, "history": history,
                    "solved": solved, "why": solved.get("message", "IK 不收敛")}
        actual_joints = move(solved["joints_deg"])
        if hasattr(calib, "seed"):
            # 下一轮（以及后面的每一步）都从"臂现在真正在哪儿"解，而不是从调用
            # 一开始的种子解：种子是计划时的参考，不是实到位置。
            calib.seed(actual_joints)
        achieved = calib.tip(calib.flange(actual_joints))
        error = target - achieved
        distance = float(np.linalg.norm(error))
        history.append({"round": round_index, "error_m": distance,
                        "target_tip_m": target.tolist(), "command_tip_m": command.tolist(),
                        "achieved_tip_m": np.asarray(achieved, dtype=float).tolist(),
                        "commanded_joints_deg": list(np.asarray(solved["joints_deg"], dtype=float)),
                        "joints_deg": list(np.asarray(actual_joints, dtype=float)),
                        "ik_position_error_m": solved.get("position_error_m"),
                        "ik_tilt_error_deg": solved.get("tilt_error_deg"),
                        "ik_joint_move_deg": solved.get("joint_move_deg"),
                        "ik_debug": solve_debug})
        if distance <= tolerance_m:
            break
        command = command + error          # 把残差补到下一次的目标上
    out = {"ok": distance <= tolerance_m, "rounds": len(history), "error_m": distance,
           # 到没到**请求点**（不是被可达性收回后的点）。error_m 仍然是相对收回后的
           # 点的距离：收回是故意的设计，但调用方得看得见收了多少（reach_clamped_m）。
           "requested_error_m": float(np.linalg.norm(requested - achieved)),
           "history": history, "solved": solved, "joints_deg": history[-1]["joints_deg"],
           "requested_tip_m": requested.tolist(), "target_tip_m": target.tolist(),
           "reach_clamped_m": float(np.linalg.norm(requested - target))}
    return out


# ---- 到达接近点即停（下爪最后一段） ----
# 2026-12-10：以前把最后 10 mm 拆成 2 mm 小步，靠"指令走不动"判断顶住了物体。
# 记录里 5 次成功全部是粗段到达就合爪；2 次失败反而是在小步里出事：小步从过期的
# 悬停种子解 IK，够不着时可达性逻辑把目标收回悬停，臂先抬 111 mm，下一步"没动"
# 被当成接触，最后在悬停高度合爪夹空（同类事故 2026-12-03 也记过一次）。
# 现在粗段到达接近点（计划抓取点上方 CONTACT_COARSE_GAP_M）就是终点，下面只剩合爪；
# 够不着就如实返回失败，由上层在合爪之前作废这一轮，不再在下爪中途重新问够不够得着。
CONTACT_COARSE_GAP_M = 0.010    # 接近点：计划抓取点上方这么多（粗段就走到这儿）
# 粗段不要求 2 mm 级到位：位置伺服静摩擦的稳态偏差实测 2–3 mm，按 move_tip 的
# 2 mm 判据经常判"没走到"、整轮作废。差 6 mm 以内都算到达。
CONTACT_COARSE_TOLERANCE_M = 0.006
# 接近点允许被可达性收回多少（米）。这是"从实到的悬停够不够得着"的余量，和粗段的
# 伺服跟随误差（上面那 6 mm）不是一回事：
#   - 两次旧故障收回 15.7 / 16.6 mm（那是细步回抬，已修掉）；
#   - 成功 0–2.1 mm；2026-12-10 的极限位置收到 6.7 mm（计划自己允许 20 mm 横向）。
# 10 mm 让"差一点点"的位置可以尝试，同时仍挡住那两次 16 mm 的故障现场。
REACH_PULL_ALLOW_M = 0.010


def approach_tip(target_tip, direction, gap_m: float) -> np.ndarray:
    """抓取点沿下降方向的反方向退回 gap_m：下爪粗段的接近点。

    下爪、预判、日志都走这一个定义，省得三处各写一遍"抓取点 + 法向 × 间隙"。
    """
    down = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(down))
    down = down / norm if norm > 1e-9 else np.array([0.0, 0.0, -1.0])
    return np.asarray(target_tip, dtype=float) - down * float(gap_m)


def descent_feasible(calib, approach_tip, rotation, *, settled_m: float,
                     max_joint_move_deg: float | None = None,
                     n_starts: int = 8) -> dict:
    """从 seed 记的当前姿态出发，按真正下爪那一步的判据，能不能到接近点。

    下爪的粗段走的就是这条路：可达性收回不超过 REACH_PULL_ALLOW_M，IK 残差
    不超过 solve 的判据 settled_m。收得比这多，说明目标根本不在它该在的位置；
    够不着就返回 ok=False，调用方应该在动臂之前作废这一轮，而不是走到一半再问。

    Returns:
        {"ok", "pulled_m", "error_m", "command_tip_m", "solved"}。
    """
    kwargs = {"settled_m": float(settled_m)}
    if max_joint_move_deg is not None:
        kwargs["max_joint_move_deg"] = float(max_joint_move_deg)
    command, pulled, solved = clamp_reachable(
        calib, approach_tip, rotation, n_starts=n_starts, solve_kwargs=kwargs)
    error = float((solved or {}).get("position_error_m") or 0.0)
    return {"ok": pulled <= REACH_PULL_ALLOW_M and error <= float(settled_m),
            "pulled_m": float(pulled), "error_m": error,
            "command_tip_m": np.asarray(command, dtype=float).tolist(),
            "solved": solved}


def descend_to_approach(calib, move, target_tip, rotation, direction,
                    coarse_gap_m: float = CONTACT_COARSE_GAP_M,
                    n_starts: int = 8, **solve_kwargs) -> dict:
    """走到抓取点上方 coarse_gap_m 的接近点就停——到达即终点，下面只剩合爪。

    Args:
        direction: 下降方向（从悬停指向承托面，一般就是 −平面法向；内部归一化）。
        coarse_gap_m: 接近点离计划抓取点多高。<=0 就一直走到抓取点。
        其余同 move_tip。

    Returns:
        与 move_tip 同形（ok/rounds/error_m/history/solved/joints_deg），另加
        `contact`、`steps`（恒为空，保留给旧记录的读取方）和 `reach_clamped_m`。
        到达时 `contact = {"detected": True, "reason": "coarse_arrived", ...}`，
        `tip_m` 是实到的停住位置；够不着时 `ok=False`、`detected=False`，
        调用方不得合爪。
    """
    target = np.asarray(target_tip, dtype=float)
    down = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(down))
    down = down / norm if norm > 1e-9 else np.array([0.0, 0.0, -1.0])
    gap = float(min(coarse_gap_m, np.linalg.norm(target))) if coarse_gap_m > 0 else 0.0
    pre = approach_tip(target, down, gap)
    history = []
    coarse = move_tip(calib, move, pre, rotation, rounds=2, n_starts=n_starts, **solve_kwargs)
    history.extend(coarse.get("history") or [])
    solved = coarse.get("solved")
    joints_deg = coarse.get("joints_deg")
    achieved = np.asarray((coarse.get("history") or [{}])[-1].get("achieved_tip_m") or pre,
                          dtype=float)
    if coarse.get("error_m") is None:
        return {"ok": False, "contact": {"detected": False}, "rounds": len(history),
                "error_m": None, "history": history, "solved": solved,
                "joints_deg": joints_deg, "steps": [],
                "why": coarse.get("why") or "下爪第一段没解出 IK"}
    clamped = float(coarse.get("reach_clamped_m") or 0.0)
    if clamped > REACH_PULL_ALLOW_M:
        # 接近点本身被可达性收回来了：目标不在 IK 能到的位置。绝不能用"收回后的点"
        # 冒充接近点去合爪——那正是 2026-12-10 在悬停高度夹空的那条路。
        return {"ok": False, "contact": {"detected": False}, "rounds": len(history),
                "error_m": coarse.get("requested_error_m"), "history": history,
                "solved": solved, "joints_deg": joints_deg, "steps": [],
                "reach_clamped_m": clamped,
                "why": "接近点从悬停够不着：IK 把目标收回了 %.1f mm（容差 %.1f mm）"
                       % (clamped * 1000.0, REACH_PULL_ALLOW_M * 1000.0)}
    coarse_err = float(coarse.get("error_m") or 0.0)
    if coarse_err > max(CONTACT_COARSE_TOLERANCE_M, 1e-6):
        # 粗段差得太多（>6 mm）：多半真够不着，或一开始就撞着别的东西。交给上层判。
        return {"ok": False, "contact": {"detected": False}, "rounds": len(history),
                "error_m": coarse.get("error_m"), "history": history,
                "solved": solved, "joints_deg": joints_deg, "steps": [],
                "reach_clamped_m": clamped, "why": coarse.get("why")}
    # `contact` 是历史字段名：现在它只表示"到了接近点"，不是"顶住了物体"。
    contact = {"detected": True,
               "track_mm": float(np.linalg.norm(target - achieved)) * 1000.0,
               "along_mm": float((target - achieved) @ down) * 1000.0,
               "tip_m": np.round(achieved, 5).tolist(),
               "reason": "coarse_arrived"}
    return {"ok": True, "contact": contact, "rounds": len(history),
            "error_m": coarse.get("error_m"), "history": history,
            "solved": solved, "joints_deg": joints_deg, "steps": [],
            "reach_clamped_m": clamped,
            "requested_error_m": coarse.get("requested_error_m"),
            "descended_mm": float((achieved - pre) @ down) * 1000.0,
            "planned_descent_mm": gap * 1000.0}


def _tilted_approach(plan, tilt_deg: float, sign: int = 1) -> np.ndarray:
    """把接近方向绕平面内偏 tilt_deg：sign=+1 朝基座那一侧仰，-1 朝外倾。"""
    approach = np.asarray(plan["approach"], dtype=float)
    approach = approach / np.linalg.norm(approach)
    if tilt_deg <= 0:
        return approach
    plane_point = np.asarray(plan["plane"]["point"], dtype=float)
    target = np.asarray(plan["grasp_tip"], dtype=float)
    normal = np.asarray(plan["plane"]["normal"], dtype=float)
    normal = normal / np.linalg.norm(normal)
    lean = -target - plane_point * 0.0          # 从目标指向基座原点（基座原点在原点）
    lean = lean - float(lean @ normal) * normal
    if float(np.linalg.norm(lean)) < 1e-9:
        return approach
    lean = lean / np.linalg.norm(lean)
    if sign < 0:
        lean = -lean
    axis = np.cross(approach, lean)
    if float(np.linalg.norm(axis)) < 1e-9:
        return approach
    axis = axis / np.linalg.norm(axis)
    angle = np.deg2rad(tilt_deg)
    rotated = (approach * np.cos(angle)
               + np.cross(axis, approach) * np.sin(angle)
               + axis * float(axis @ approach) * (1 - np.cos(angle)))
    return rotated / np.linalg.norm(rotated)
