# v69: preserve v68 low-loiter discipline, reopen a small SEARCH reserve (1-2 UAV) and soften energy losses toward the 20-point band.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# v69: keep zero-confirm recovery and low loiter, but explicitly reserve a tiny search contingent and slightly safer return margins.

STATE_SEARCH = 0
STATE_TRACK = 1
STATE_CONFIRM = 2
STATE_RETURN = 3
STATE_RESUPPLY = 4
STATE_LOITER = 5

STATE_NAMES = {
    STATE_SEARCH: "SEARCH",
    STATE_TRACK: "TRACK",
    STATE_CONFIRM: "CONFIRM",
    STATE_RETURN: "RETURN",
    STATE_RESUPPLY: "RESUPPLY",
    STATE_LOITER: "LOITER",
}


def normalize(v):
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


def limit_norm(v, max_norm):
    n = np.linalg.norm(v)
    if n <= max_norm:
        return v
    return v / max(n, 1e-12) * max_norm


def perpendicular(v):
    return np.array([-v[1], v[0]], dtype=float)


def point_segment_distance(a, b, p):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.dot(p - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def bounce_positions(pos, vel, lo, hi):
    for d in range(2):
        low_mask = pos[:, d] < lo
        if np.any(low_mask):
            pos[low_mask, d] = lo + (lo - pos[low_mask, d])
            vel[low_mask, d] *= -1.0

        high_mask = pos[:, d] > hi
        if np.any(high_mask):
            pos[high_mask, d] = hi - (pos[high_mask, d] - hi)
            vel[high_mask, d] *= -1.0
    return pos, vel


def nearest_point_idx(point, candidates):
    d = np.linalg.norm(candidates - point[None, :], axis=1)
    return int(np.argmin(d))


def ring_positions(center, n_points, radius):
    ang = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    return center[None, :] + np.column_stack((np.cos(ang), np.sin(ang))) * radius


def build_components(positions, comm_radius):
    n = len(positions)
    if n == 0:
        return []
    adj = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2) <= comm_radius
    graph = csr_matrix(adj.astype(np.int8))
    n_comp, labels = connected_components(graph, directed=False, return_labels=True)
    components = []
    for comp_id in range(n_comp):
        comp = np.where(labels == comp_id)[0].astype(int)
        if len(comp) > 0:
            components.append(comp)
    return components


def pairwise_barrier_force(pos_i, positions, safe_distance, self_idx):
    """Strong repulsive barrier near other UAVs."""
    diffs = pos_i - positions
    dists = np.linalg.norm(diffs, axis=1)
    force = np.zeros(2, dtype=float)
    for j, d in enumerate(dists):
        if j == self_idx or d < 1e-9:
            continue
        if d >= safe_distance:
            continue
        barrier = min((safe_distance / max(d, 0.25)) ** 2 - 1.0, 24.0)
        force += normalize(diffs[j]) * barrier
    return force


def target_barrier_force(pos_i, target_positions, min_range):
    """Repel the UAV from ANY target if it violates the global standoff radius."""
    force = np.zeros(2, dtype=float)
    for tp in target_positions:
        rel = pos_i - tp
        d = np.linalg.norm(rel)
        if d < min_range:
            if d < 1e-9:
                rel = np.array([1.0, 0.0], dtype=float)
                d = 1e-9
            violation = (min_range - d) / max(min_range, 1e-9)
            barrier = min(4.0 * (violation + 2.0 * violation**2 + violation**3), 30.0)
            force += normalize(rel) * barrier
    return force


def component_rejoin_force(pos_i, my_cid, component_sizes, component_leader_by_cid, uav_pos, scn):
    """Pull small / isolated components toward the nearest active foreign component leader."""
    if my_cid < 0:
        return np.zeros(2, dtype=float)

    my_size = int(component_sizes.get(my_cid, 1))
    if my_size > scn.small_component_threshold:
        return np.zeros(2, dtype=float)

    candidates = [(cid, lid) for cid, lid in component_leader_by_cid.items() if cid != my_cid]
    if not candidates:
        return np.zeros(2, dtype=float)

    nearest_cid, nearest_leader = min(
        candidates,
        key=lambda item: np.linalg.norm(uav_pos[item[1]] - pos_i)
    )
    return normalize(uav_pos[nearest_leader] - pos_i)


def component_target_hints(components, visible, local_memory_pos, local_memory_age, scn):
    """Return per-component freshest target hints for sub-leader style coordination."""
    agent_component_id = np.full(scn.n_uav, -1, dtype=int)
    comp_target_hint = {}
    comp_target_point = {}

    for cid, comp in enumerate(components):
        agent_component_id[comp] = cid
        vis_counts = np.sum(visible[comp], axis=0)
        best_target = -1
        best_key = (10**9, 10**9)

        for h in np.where(vis_counts > 0)[0]:
            freshest_age = int(np.min(local_memory_age[comp, h]))
            key = (-int(vis_counts[h]), freshest_age)
            if key < best_key:
                best_key = key
                best_target = int(h)

        if best_target < 0:
            for h in range(scn.n_targets):
                freshest_age = int(np.min(local_memory_age[comp, h]))
                if freshest_age <= scn.target_memory_steps:
                    key = (0, freshest_age)
                    if key < best_key:
                        best_key = key
                        best_target = int(h)

        if best_target >= 0:
            local_ages = local_memory_age[comp, best_target]
            src_local = int(np.argmin(local_ages))
            src_idx = int(comp[src_local])
            comp_target_hint[cid] = best_target
            comp_target_point[cid] = local_memory_pos[src_idx, best_target].copy()

    return agent_component_id, comp_target_hint, comp_target_point


def target_need_value(h, target_track_steps, target_confirm_steps, confirmed_now, scn):
    track_steps = float(target_track_steps[h])
    raw_confirm_steps = float(target_confirm_steps[h])
    soft_confirm_steps = softened_confirm_steps(raw_confirm_steps, scn)

    track_term = scn.target_track_need_weight / (1.0 + track_steps)
    confirm_term = scn.target_confirm_need_weight / (1.0 + soft_confirm_steps)
    need = track_term + confirm_term

    if raw_confirm_steps < 1.0:
        need += scn.target_unconfirmed_bonus

    # confirm adımı düşük kalan hedefleri özellikle öne çek
    confirm_deficit = max(track_steps - 1.5 * soft_confirm_steps, 0.0)
    need += scn.target_confirm_deficit_gain * confirm_deficit / (1.0 + track_steps)

    if track_steps >= float(scn.confirm_debt_trigger_track_steps) and raw_confirm_steps < float(scn.confirm_debt_max_confirm_steps):
        debt_scale = (track_steps - float(scn.confirm_debt_trigger_track_steps)) / max(float(scn.confirm_debt_trigger_track_steps), 1.0)
        confirm_gap_scale = 1.0 - clamp01(raw_confirm_steps / max(float(scn.confirm_debt_max_confirm_steps), 1.0))
        need += 0.50 * scn.confirm_debt_escalation_gain * max(debt_scale, 0.0) * confirm_gap_scale

    # Aynı hedefte aşırı uzun CONFIRM kalışına azalan getiri ve hafif geri itme
    cap = max(float(scn.confirm_need_saturation_steps), 1.0)
    if raw_confirm_steps > cap:
        overservice = raw_confirm_steps - cap
        need -= scn.confirm_overservice_penalty_gain * overservice / cap

    if confirmed_now[h]:
        need += 0.15 * confirm_term
    return float(max(need, 0.0))


def clamp01(x):
    return float(np.clip(float(x), 0.0, 1.0))


def softened_confirm_steps(confirm_steps, scn):
    confirm_steps = float(confirm_steps)
    cap = max(float(scn.confirm_need_saturation_steps), 1.0)
    if confirm_steps <= cap:
        return confirm_steps
    return cap + float(scn.confirm_need_soft_factor) * (confirm_steps - cap)


def target_service_state(
    target_idx,
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    softened_all_confirm = np.array([softened_confirm_steps(v, scn) for v in target_confirm_steps], dtype=float)
    max_confirm = max(float(np.max(softened_all_confirm)), 1.0)
    track_steps = float(target_track_steps[target_idx])
    confirm_steps = float(target_confirm_steps[target_idx])
    soft_confirm_steps = softened_confirm_steps(confirm_steps, scn)
    credit_ratio = clamp01(float(target_confirm_credit[target_idx]) / max(float(scn.confirm_credit_required), 1e-9))
    confirm_ratio = clamp01(soft_confirm_steps / max_confirm)
    low_confirm_need = 1.0 - confirm_ratio
    confirm_gap_ratio = clamp01(max(track_steps - soft_confirm_steps, 0.0) / max(track_steps, 1.0))
    zero_confirm = 1.0 if confirm_steps <= 0.0 else 0.0
    min_confirm_target = int(np.argmin(softened_all_confirm + 0.20 * target_confirm_credit))
    is_min_confirm = 1.0 if target_idx == min_confirm_target else 0.0
    confirmed_flag = 1.0 if bool(confirmed_now[target_idx]) else 0.0
    credit_need = 1.0 - credit_ratio
    debt_track = clamp01((track_steps - float(scn.confirm_debt_trigger_track_steps)) / max(float(scn.confirm_debt_trigger_track_steps), 1.0))
    confirm_ok = clamp01(confirm_steps / max(float(scn.confirm_debt_max_confirm_steps), 1.0))
    confirm_debt_escalation = debt_track * (1.0 - confirm_ok)
    return {
        "credit_ratio": credit_ratio,
        "credit_need": credit_need,
        "low_confirm_need": low_confirm_need,
        "confirm_gap_ratio": confirm_gap_ratio,
        "zero_confirm": zero_confirm,
        "is_min_confirm": is_min_confirm,
        "confirmed_flag": confirmed_flag,
        "confirm_debt_escalation": confirm_debt_escalation,
    }


def zero_confirm_recovery_score(
    target_idx,
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    service = target_service_state(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )
    track_steps = float(target_track_steps[target_idx])
    confirm_steps = float(target_confirm_steps[target_idx])

    if confirm_steps > 0.0:
        return 0.0

    trigger = max(float(scn.zero_confirm_recovery_trigger_track_steps), 1.0)
    debt_scale = max(track_steps - trigger, 0.0) / trigger

    score = (
        service["zero_confirm"]
        + 0.60 * service["confirm_gap_ratio"]
        + 0.45 * service["low_confirm_need"]
        + scn.zero_confirm_recovery_gain * debt_scale
    )
    return float(max(score, 0.0))


def critical_zero_confirm_target(
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    best_h = -1
    best_score = -1e18
    for h in range(scn.n_targets):
        zc = zero_confirm_recovery_score(
            h,
            target_track_steps,
            target_confirm_steps,
            target_confirm_credit,
            confirmed_now,
            scn,
        )
        need = target_need_value(h, target_track_steps, target_confirm_steps, confirmed_now, scn)
        confirm_steps = float(target_confirm_steps[h])
        track_steps = float(target_track_steps[h])
        score = zc + 0.22 * need
        if confirm_steps <= 0.0:
            score += 0.40
        if track_steps >= float(scn.confirm_debt_trigger_track_steps):
            score += scn.global_zero_confirm_focus_bonus
        if score > best_score:
            best_score = score
            best_h = int(h)
    if best_score < float(scn.global_zero_confirm_trigger_score):
        return -1
    return int(best_h)


def desired_load_for_target(
    target_idx,
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    service = target_service_state(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )
    desired = 1.0
    desired += 1.10 * service["credit_need"]
    desired += (0.90 + scn.target_confirm_gap_load_gain) * service["confirm_gap_ratio"]
    desired += scn.target_low_confirm_load_bonus * service["low_confirm_need"]
    desired += scn.confirm_debt_load_gain * service["confirm_debt_escalation"]

    if service["confirmed_flag"] > 0.0:
        desired = max(desired, float(scn.confirm_required_uav))

    if service["zero_confirm"] > 0.0:
        desired += 1.0 + scn.target_zero_confirm_load_boost

    desired += scn.zero_confirm_recovery_load_boost * zero_confirm_recovery_score(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )

    desired += scn.target_min_confirm_priority_bonus * service["is_min_confirm"]
    return float(desired)


def balanced_component_target_hints(
    components,
    visible,
    local_memory_pos,
    local_memory_age,
    positions,
    current_target_pos,
    battery,
    states,
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    agent_component_id = np.full(scn.n_uav, -1, dtype=int)
    component_sizes = {}
    comp_target_hint = {}
    comp_target_point = {}
    comp_seed_leaders = {}
    target_loads = np.zeros(scn.n_targets, dtype=float)
    map_span = max(float(scn.map_max - scn.map_min), 1.0)

    order = sorted(range(len(components)), key=lambda cid: (-len(components[cid]), cid))
    for cid in order:
        comp = np.asarray(components[cid], dtype=int)
        agent_component_id[comp] = cid
        component_sizes[cid] = int(len(comp))

        comp_active = [int(i) for i in comp if states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)]
        if comp_active:
            seed_leader = max(comp_active, key=lambda idx: float(battery[idx]))
        else:
            seed_leader = max([int(i) for i in comp], key=lambda idx: float(battery[idx]))
        comp_seed_leaders[cid] = int(seed_leader)

        best_score = -1e18
        best_target = -1
        best_point = None

        for h in range(scn.n_targets):
            dist_comp = float(np.min(np.linalg.norm(positions[comp] - current_target_pos[h][None, :], axis=1)))
            dist_norm = clamp01(dist_comp / map_span)
            vis_ratio = clamp01(float(np.sum(visible[comp, h])) / max(float(len(comp)), 1.0))
            freshest_age = float(np.min(local_memory_age[comp, h]))
            freshness_ratio = clamp01((scn.target_memory_steps - freshest_age) / max(float(scn.target_memory_steps), 1.0))
            need = target_need_value(h, target_track_steps, target_confirm_steps, confirmed_now, scn)
            quota_term = assignment_quota_score(
                h,
                target_loads,
                target_track_steps,
                target_confirm_steps,
                target_confirm_credit,
                confirmed_now,
                scn,
            )
            service = target_service_state(
                h,
                target_track_steps,
                target_confirm_steps,
                target_confirm_credit,
                confirmed_now,
                scn,
            )

            score = (
                need
                + quota_term
                + scn.target_hint_visibility_weight * vis_ratio
                + scn.target_hint_freshness_weight * freshness_ratio
                + scn.target_hint_low_confirm_weight * service["low_confirm_need"]
                + scn.target_hint_service_gap_weight * service["confirm_gap_ratio"]
                + scn.confirm_debt_hint_bonus * service["confirm_debt_escalation"]
                + scn.zero_confirm_recovery_hint_bonus * zero_confirm_recovery_score(
                    h,
                    target_track_steps,
                    target_confirm_steps,
                    target_confirm_credit,
                    confirmed_now,
                    scn,
                )
                - scn.target_hint_distance_weight * dist_norm
                - scn.target_balance_weight * float(target_loads[h])
            )

            if service["zero_confirm"] > 0.0:
                score += scn.target_zero_confirm_priority_bonus + scn.target_hint_zero_confirm_bonus
            if service["is_min_confirm"] > 0.0:
                score += 0.45 * scn.target_min_confirm_priority_bonus
            if vis_ratio > 0.0:
                score += scn.target_hint_visible_contact_bonus

            if freshest_age <= scn.target_memory_steps:
                local_ages = local_memory_age[comp, h]
                src_local = int(np.argmin(local_ages))
                src_idx = int(comp[src_local])
                point = local_memory_pos[src_idx, h].copy()
            else:
                point = current_target_pos[h].copy()

            if score > best_score:
                best_score = score
                best_target = int(h)
                best_point = point

        if best_target >= 0:
            comp_target_hint[cid] = best_target
            comp_target_point[cid] = best_point
            target_loads[best_target] += 1.0

    return agent_component_id, comp_target_hint, comp_target_point, component_sizes, comp_seed_leaders


def assignment_quota_score(
    target_idx,
    target_loads,
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    desired_load = desired_load_for_target(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )
    service = target_service_state(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )

    deficit = desired_load - float(target_loads[target_idx])
    quota_score = 0.0
    if deficit > 0.0:
        quota_score += scn.target_quota_underfill_gain * deficit
    else:
        quota_score -= scn.target_quota_overfill_penalty * abs(deficit)

    max_confirm = max(float(np.max(target_confirm_steps)), 1.0)
    confirm_gap = max_confirm - float(target_confirm_steps[target_idx])
    relative_confirm_gap = confirm_gap / max(max_confirm, 1.0)

    quota_score += scn.target_confirm_credit_bias * service["credit_need"]
    quota_score += scn.target_low_confirm_bonus_gain * service["low_confirm_need"]
    quota_score += scn.target_low_confirm_hard_bias * service["zero_confirm"]
    quota_score += scn.target_min_confirm_priority_bonus * service["is_min_confirm"]
    quota_score += (0.55 + 0.45 * scn.target_confirm_gap_load_gain) * service["confirm_gap_ratio"]
    quota_score += scn.confirm_debt_escalation_gain * service["confirm_debt_escalation"]
    quota_score += scn.zero_confirm_recovery_quota_gain * zero_confirm_recovery_score(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )
    quota_score += 0.65 * relative_confirm_gap

    if service["confirmed_flag"] <= 0.0:
        quota_score += 0.35

    return float(quota_score)


def tracker_return_softness(
    target_idx,
    track_dist,
    visible_now,
    target_track_steps,
    target_confirm_steps,
    target_confirm_credit,
    confirmed_now,
    scn,
):
    service = target_service_state(
        target_idx,
        target_track_steps,
        target_confirm_steps,
        target_confirm_credit,
        confirmed_now,
        scn,
    )
    near_band = max(effective_standoff_radius(scn) + scn.track_close_return_band, scn.dist_relax_band_multiplier * scn.detect_radius)
    far_band = max(near_band + 1.0, 1.8 * scn.detect_radius)
    if track_dist <= near_band:
        proximity_alpha = 0.0
    elif track_dist >= far_band:
        proximity_alpha = 1.0
    else:
        proximity_alpha = (track_dist - near_band) / max(far_band - near_band, 1e-9)
    closeness = 1.0 - proximity_alpha

    utility_priority = (
        0.48 * service["low_confirm_need"]
        + 0.35 * service["confirm_gap_ratio"]
        + 0.60 * service["zero_confirm"]
        + 0.30 * service["is_min_confirm"]
        + 0.22 * service["credit_need"]
    )
    if visible_now:
        utility_priority += 0.32
    utility_priority = clamp01(utility_priority)

    role_relax = scn.near_target_return_relax * closeness
    role_relax += scn.track_useful_return_relax * utility_priority * closeness
    proactive_scale = scn.track_close_proactive_softening + (1.0 - scn.track_close_proactive_softening) * proximity_alpha
    proactive_scale *= max(0.62, 1.0 - scn.track_visible_return_relax * utility_priority * closeness)
    track_scale = scn.track_close_return_softening + (1.0 - scn.track_close_return_softening) * proximity_alpha
    return float(role_relax), float(track_scale), float(proactive_scale), float(utility_priority)


def confirm_feasible(target_idx, reserved_members, dist_to_targets, battery, states, scn):
    members = [
        int(i) for i in reserved_members
        if states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)
    ]
    if len(members) < scn.confirm_required_uav:
        return False

    near_count = int(np.sum([dist_to_targets[i, target_idx] <= scn.confirm_radius for i in members]))
    if near_count < 1:
        return False

    support_count = int(np.sum([dist_to_targets[i, target_idx] <= scn.confirm_support_radius for i in members]))
    if support_count < scn.confirm_required_uav:
        return False

    mean_dist = float(np.mean([dist_to_targets[i, target_idx] for i in members]))
    if mean_dist > 0.88 * scn.confirm_support_radius:
        return False

    battery_floor = max(0.18 * scn.battery_capacity, 0.55 * scn.low_battery_return_fraction * scn.battery_capacity)
    if np.sum([battery[i] >= battery_floor for i in members]) < scn.confirm_required_uav:
        return False

    closest = float(np.min([dist_to_targets[i, target_idx] for i in members]))
    if closest > 0.95 * scn.confirm_radius:
        return False

    return True


def update_confirm_credit(
    target_idx,
    reserved_members,
    dist_to_targets,
    visible_count,
    target_confirm_credit,
    target_observation_memory,
    states,
    scn,
):
    members = [
        int(i) for i in reserved_members
        if states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)
    ]
    support_count = int(np.sum([dist_to_targets[i, target_idx] <= scn.confirm_support_radius for i in members])) if members else 0
    near_count = int(np.sum([dist_to_targets[i, target_idx] <= scn.confirm_radius for i in members])) if members else 0
    best_dist = float(np.min([dist_to_targets[i, target_idx] for i in members])) if members else np.inf

    observed_now = bool(visible_count > 0 or support_count > 0 or near_count > 0)
    if observed_now:
        target_observation_memory[target_idx] = min(
            float(scn.confirm_credit_window_steps),
            float(target_observation_memory[target_idx])
            + 1.0
            + 0.35 * support_count
            + 0.25 * near_count
            + 0.10 * min(visible_count, 2),
        )
    else:
        target_observation_memory[target_idx] = max(
            0.0,
            float(target_observation_memory[target_idx]) - 1.0,
        )

    obs_ratio = min(
        float(target_observation_memory[target_idx]) / max(float(scn.confirm_credit_window_steps), 1e-9),
        1.0,
    )

    gain = 0.0
    single_support = support_count == 1
    single_close = single_support and (
        near_count >= 1 or (np.isfinite(best_dist) and best_dist <= scn.confirm_support_radius)
    )
    single_sequence_ready = single_support and obs_ratio >= 0.25
    single_deep_sequence = single_support and obs_ratio >= 0.60

    if support_count >= scn.confirm_required_uav and near_count >= 1:
        gain += scn.confirm_credit_gain_full
    elif support_count >= max(1, scn.confirm_required_uav - 1):
        gain += scn.confirm_credit_gain_partial
        if single_close:
            gain += scn.confirm_credit_gain_single_near
    elif visible_count > 0:
        gain += scn.confirm_credit_visible_gain

    if observed_now:
        gain += scn.confirm_credit_window_gain * obs_ratio

    if single_sequence_ready:
        gain += scn.confirm_credit_single_memory_gain * (0.55 + 0.65 * obs_ratio)
        if single_close:
            gain += 0.60 * scn.confirm_credit_gain_single_near * (0.50 + obs_ratio)
            gain += scn.confirm_credit_single_commit_boost * (0.35 + 0.65 * obs_ratio)
    elif visible_count > 0 and obs_ratio > 0.0:
        gain += scn.confirm_credit_single_visible_sequence_gain * (0.35 + 0.65 * obs_ratio)

    if single_deep_sequence:
        gain += 0.40 * scn.confirm_credit_single_memory_gain
        gain += 0.35 * scn.confirm_credit_single_commit_boost

    if np.isfinite(best_dist) and best_dist <= scn.confirm_support_radius:
        proximity_bonus = max(scn.confirm_support_radius - best_dist, 0.0) / max(scn.confirm_support_radius, 1e-9)
        gain += scn.confirm_credit_memory_bonus * proximity_bonus
        gain += scn.confirm_credit_temporal_proximity_gain * obs_ratio
        if single_support:
            gain += 0.65 * scn.confirm_credit_temporal_proximity_gain * obs_ratio
    elif visible_count > 0:
        gain += 0.55 * scn.confirm_credit_temporal_proximity_gain * obs_ratio

    if gain > 0.0:
        target_confirm_credit[target_idx] = min(
            float(scn.confirm_credit_required) + 1.5,
            float(target_confirm_credit[target_idx]) + gain,
        )
    else:
        decay = scn.confirm_credit_decay_active if observed_now else scn.confirm_credit_decay_idle
        target_confirm_credit[target_idx] = max(
            0.0,
            float(target_confirm_credit[target_idx]) - decay,
        )
    return (
        float(target_confirm_credit[target_idx]),
        support_count,
        near_count,
        best_dist,
        float(target_observation_memory[target_idx]),
        float(gain),
    )


def desired_tracking_standoff_radius(scn):
    return float(scn.min_tracking_standoff_m)


def hard_safety_standoff_radius(scn):
    return float(min(scn.min_tracking_standoff_m, scn.hard_confirm_inner_band_m))


def soft_confirm_band_allowed(uav_idx, target_idx, pos, target_pos, battery, states, assigned_target, soft_band_timer, scn):
    if not scn.enable_confirm_soft_band:
        return False
    if states[uav_idx] != STATE_CONFIRM or int(assigned_target[uav_idx]) != int(target_idx):
        return False
    if battery[uav_idx] < scn.confirm_soft_band_min_battery_frac * scn.battery_capacity:
        return False
    if soft_band_timer is not None and soft_band_timer[uav_idx] >= scn.confirm_soft_band_max_steps:
        return False

    close_confirm = 0
    local_neighbors = 0
    for j in range(len(pos)):
        if j == uav_idx or states[j] in (STATE_RETURN, STATE_RESUPPLY):
            continue
        d_to_target = float(np.linalg.norm(pos[j] - target_pos[target_idx]))
        if int(assigned_target[j]) == int(target_idx) and states[j] == STATE_CONFIRM and d_to_target <= scn.confirm_soft_band_local_density_radius:
            close_confirm += 1
        if d_to_target <= scn.confirm_soft_band_local_density_radius:
            local_neighbors += 1

    if close_confirm >= scn.confirm_soft_band_max_uav:
        return False
    if local_neighbors > scn.confirm_soft_band_max_neighbors:
        return False

    for center, radius in zip(scn.obstacle_centers, scn.obstacle_radii):
        clearance = radius + scn.obstacle_margin + scn.confirm_soft_band_obstacle_clearance
        if point_segment_distance(pos[uav_idx], target_pos[target_idx], center) < clearance:
            return False

    return True


def target_exclusion_radius_for_uav(uav_idx, target_idx, pos, target_pos, battery, states, assigned_target, soft_band_timer, scn, for_projection=False):
    desired = desired_tracking_standoff_radius(scn)
    hard = hard_safety_standoff_radius(scn)
    if soft_confirm_band_allowed(uav_idx, target_idx, pos, target_pos, battery, states, assigned_target, soft_band_timer, scn):
        if for_projection:
            return hard + scn.confirm_soft_band_projection_margin
        return hard
    return desired


def effective_standoff_radius(scn):
    return desired_tracking_standoff_radius(scn)


def dynamic_return_energy_margin(pos, scn):
    dist_to_supply = np.min(np.linalg.norm(scn.supply_points - pos, axis=1))
    map_span = max(float(scn.map_max - scn.map_min), 1.0)
    dist_norm = float(np.clip(dist_to_supply / map_span, 0.0, 1.0))
    dynamic_margin = (
        scn.return_energy_margin
        + scn.return_energy_margin_distance_gain * dist_to_supply
        + scn.return_energy_margin_far_bonus * dist_norm
    )
    return min(dynamic_margin, scn.return_energy_margin_cap)


def estimate_return_energy(pos, scn):
    dist_to_supply = np.min(np.linalg.norm(scn.supply_points - pos, axis=1))
    direct_need = scn.return_energy_factor * dist_to_supply * scn.battery_consumption_per_step
    safety_reserve = dynamic_return_energy_margin(pos, scn) + scn.energy_obstacle_reserve
    return direct_need + safety_reserve


def grid_index_from_pos(pos, scn):
    gx = int(np.clip((pos[0] - scn.map_min) / max(scn.cover_grid_size, 1e-9), 0, scn.n_grid - 1))
    gy = int(np.clip((pos[1] - scn.map_min) / max(scn.cover_grid_size, 1e-9), 0, scn.n_grid - 1))
    return gx, gy


def grid_center_from_index(gx, gy, scn):
    return np.array([
        scn.map_min + (gx + 0.5) * scn.cover_grid_size,
        scn.map_min + (gy + 0.5) * scn.cover_grid_size,
    ], dtype=float)


def exploration_frontier_score(gx, gy, coverage_heat, recent_coverage_heat, scn):
    c = float(coverage_heat[gx, gy])
    rc = float(recent_coverage_heat[gx, gy])
    n_grid = coverage_heat.shape[0]
    neigh_vals = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            nx, ny = gx + dx, gy + dy
            if 0 <= nx < n_grid and 0 <= ny < n_grid and not (dx == 0 and dy == 0):
                neigh_vals.append(float(coverage_heat[nx, ny]))

    local_mean = np.mean(neigh_vals) if neigh_vals else c
    frontier_bonus = max(local_mean - c, 0.0)
    score = (
        scn.exploration_frontier_weight * (1.0 / (1.0 + c))
        + 0.75 * frontier_bonus
        - scn.exploration_recent_heat_avoid_weight * (rc / (1.0 + rc))
    )
    return float(score)


def select_component_search_goal(comp, uav_pos, coverage_heat, recent_coverage_heat, chosen_goals, scn):
    best_score = -1e18
    best_center = None
    comp_center = np.mean(uav_pos[comp], axis=0)

    for gx in range(scn.n_grid):
        for gy in range(scn.n_grid):
            center = grid_center_from_index(gx, gy, scn)
            min_sep_pen = 0.0
            if chosen_goals:
                min_goal_dist = min(np.linalg.norm(center - g) for g in chosen_goals)
                min_sep_pen = scn.exploration_component_spread_weight / max(min_goal_dist, 1.0)
            dist_pen = 0.015 * np.linalg.norm(center - comp_center)
            score = exploration_frontier_score(gx, gy, coverage_heat, recent_coverage_heat, scn) - min_sep_pen - dist_pen
            if score > best_score:
                best_score = score
                best_center = center.copy()

    if best_center is None:
        best_center = comp_center.copy()
    return best_center


def update_search_waypoints_pso(search_ids, uav_pos, search_waypoints, search_waypoint_vel, search_pbest, search_pbest_score, coverage_heat, recent_coverage_heat, scn, rng):
    if len(search_ids) == 0:
        return search_waypoints, search_waypoint_vel, search_pbest, search_pbest_score

    candidate_scores = np.full(scn.n_uav, -1e18, dtype=float)

    for i in search_ids:
        gx, gy = grid_index_from_pos(uav_pos[i], scn)
        current_score = exploration_frontier_score(gx, gy, coverage_heat, recent_coverage_heat, scn)
        candidate_scores[i] = current_score
        if current_score > search_pbest_score[i]:
            search_pbest_score[i] = current_score
            search_pbest[i] = uav_pos[i].copy()

    gbest_idx = int(search_ids[np.argmax(candidate_scores[search_ids])])
    gbest = search_pbest[gbest_idx].copy()

    for i in search_ids:
        r1 = rng.random(2)
        r2 = rng.random(2)
        search_waypoint_vel[i] = (
            scn.exploration_pso_inertia * search_waypoint_vel[i]
            + scn.exploration_pso_c1 * r1 * (search_pbest[i] - uav_pos[i])
            + scn.exploration_pso_c2 * r2 * (gbest - uav_pos[i])
            + rng.normal(0.0, scn.exploration_pso_jitter, size=2)
        )
        search_waypoint_vel[i] = limit_norm(search_waypoint_vel[i], 2.0 * scn.uav_max_speed)
        candidate_wp = uav_pos[i] + search_waypoint_vel[i]
        search_waypoints[i] = np.clip(candidate_wp, scn.map_min, scn.map_max)

    return search_waypoints, search_waypoint_vel, search_pbest, search_pbest_score


def build_search_waypoints(states, components, uav_pos, coverage_heat, recent_coverage_heat, search_waypoints, search_waypoint_age, search_waypoint_vel, search_pbest, search_pbest_score, scn, rng):
    chosen_goals = []
    component_goals = {}
    search_ids = np.where(states == STATE_SEARCH)[0]

    for comp in components:
        comp = np.asarray(comp, dtype=int)
        search_members = [int(i) for i in comp if states[i] == STATE_SEARCH]
        if not search_members:
            continue
        goal = select_component_search_goal(comp, uav_pos, coverage_heat, recent_coverage_heat, chosen_goals, scn)
        chosen_goals.append(goal.copy())
        for i in search_members:
            component_goals[i] = goal.copy()

    for i in search_ids:
        if search_waypoint_age[i] <= 0 or i not in component_goals:
            search_waypoints[i] = component_goals.get(i, uav_pos[i].copy())
            search_waypoint_age[i] = scn.exploration_waypoint_refresh_steps
        else:
            search_waypoint_age[i] -= 1

    search_waypoints, search_waypoint_vel, search_pbest, search_pbest_score = update_search_waypoints_pso(
        search_ids, uav_pos, search_waypoints, search_waypoint_vel, search_pbest, search_pbest_score, coverage_heat, recent_coverage_heat, scn, rng
    )

    for i in search_ids:
        if i in component_goals:
            search_waypoints[i] = (
                (1.0 - scn.search_guidance_blend) * search_waypoints[i]
                + scn.search_guidance_blend * component_goals[i]
            )
            search_waypoints[i] = np.clip(search_waypoints[i], scn.map_min, scn.map_max)

    return search_waypoints, search_waypoint_age, search_waypoint_vel, search_pbest, search_pbest_score


def state_force_scales(state):
    if state == STATE_SEARCH:
        return {
            "sep": 1.10, "align": 1.00, "coh": 0.95, "target": 0.55,
            "obst": 1.30, "cover": 1.15, "mission": 0.90, "noise": 0.55,
            "return": 0.0, "orbit": 0.0, "form": 1.00, "pair": 1.25,
        }
    if state == STATE_TRACK:
        return {
            "sep": 1.20, "align": 0.85, "coh": 0.70, "target": 1.00,
            "obst": 1.35, "cover": 0.35, "mission": 1.00, "noise": 0.0,
            "return": 0.0, "orbit": 0.35, "form": 0.45, "pair": 1.45,
        }
    if state == STATE_CONFIRM:
        return {
            "sep": 1.35, "align": 0.65, "coh": 0.55, "target": 0.85,
            "obst": 1.45, "cover": 0.0, "mission": 1.05, "noise": 0.0,
            "return": 0.0, "orbit": 1.20, "form": 0.0, "pair": 1.60,
        }
    if state == STATE_RETURN:
        return {
            "sep": 1.20, "align": 0.40, "coh": 0.20, "target": 0.0,
            "obst": 1.50, "cover": 0.0, "mission": 0.0, "noise": 0.0,
            "return": 1.40, "orbit": 0.0, "form": 0.0, "pair": 1.55,
        }
    if state == STATE_LOITER:
        return {
            "sep": 0.75, "align": 0.10, "coh": 0.00, "target": 0.15,
            "obst": 1.20, "cover": 0.0, "mission": 0.30, "noise": 0.0,
            "return": 0.10, "orbit": 0.0, "form": 0.0, "pair": 1.20,
        }
    return {
        "sep": 0.0, "align": 0.0, "coh": 0.0, "target": 0.0,
        "obst": 0.0, "cover": 0.0, "mission": 0.0, "noise": 0.0,
        "return": 0.0, "orbit": 0.0, "form": 0.0, "pair": 0.0,
    }


def apply_hard_safety_projection(candidate_pos, old_pos, target_pos, scn, assigned_target, states, battery, soft_confirm_band_timer=None):
    """Project positions back into a safe set after motion update.

    v45 note:
    - 12.0 m remains the desired tracking standoff.
    - 10.5 m inner confirm band is treated as a true hard wall.
    - target/obstacle/pairwise projections are iterated so later corrections
      cannot push a UAV back inside the hard target band.
    """
    pos = np.clip(candidate_pos.copy(), scn.map_min, scn.map_max)

    def _project_targets(current_pos):
        for i in range(len(current_pos)):
            if states[i] == STATE_RESUPPLY:
                continue
            for h in range(len(target_pos)):
                rel = current_pos[i] - target_pos[h]
                d = np.linalg.norm(rel)
                min_range = target_exclusion_radius_for_uav(
                    i, h, current_pos, target_pos, battery, states, assigned_target, soft_confirm_band_timer, scn, for_projection=True
                )
                if d < min_range:
                    if d < 1e-9:
                        rel = normalize(old_pos[i] - target_pos[h])
                        if np.linalg.norm(rel) < 1e-9:
                            rel = np.array([1.0, 0.0], dtype=float)
                    current_pos[i] = target_pos[h] + normalize(rel) * min_range
        return current_pos

    def _project_obstacles(current_pos):
        for i in range(len(current_pos)):
            for center, radius in zip(scn.obstacle_centers, scn.obstacle_radii):
                safe_r = radius + scn.obstacle_margin + scn.hard_obstacle_buffer
                rel = current_pos[i] - center
                d = np.linalg.norm(rel)
                if d < safe_r:
                    if d < 1e-9:
                        rel = normalize(old_pos[i] - center)
                        if np.linalg.norm(rel) < 1e-9:
                            rel = np.array([1.0, 0.0], dtype=float)
                    current_pos[i] = center + normalize(rel) * safe_r
        return current_pos

    n_passes = max(int(getattr(scn, "hard_projection_passes", 5)), 1)
    for _ in range(n_passes):
        prev = pos.copy()
        pos = _project_targets(pos)
        pos = _project_obstacles(pos)

        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                rel = pos[i] - pos[j]
                d = np.linalg.norm(rel)
                if d < scn.safe_distance:
                    if d < 1e-9:
                        rel = np.array([1.0, 0.0], dtype=float)
                        d = 1e-9
                    push = 0.5 * (scn.safe_distance - d) * normalize(rel)
                    pos[i] += push
                    pos[j] -= push

        pos = np.clip(pos, scn.map_min, scn.map_max)
        pos = _project_targets(pos)
        pos = _project_obstacles(pos)
        pos = np.clip(pos, scn.map_min, scn.map_max)

        if np.max(np.linalg.norm(pos - prev, axis=1)) < 1e-9:
            break

    hard_inner = hard_safety_standoff_radius(scn) + max(float(getattr(scn, "hard_standoff_tolerance", 0.0)), 0.0)
    for i in range(len(pos)):
        if states[i] == STATE_RESUPPLY:
            continue
        for h in range(len(target_pos)):
            rel = pos[i] - target_pos[h]
            d = np.linalg.norm(rel)
            allow_soft = soft_confirm_band_allowed(i, h, pos, target_pos, battery, states, assigned_target, soft_confirm_band_timer, scn)
            floor_radius = hard_inner if allow_soft else desired_tracking_standoff_radius(scn)
            if d < floor_radius:
                if d < 1e-9:
                    rel = normalize(old_pos[i] - target_pos[h])
                    if np.linalg.norm(rel) < 1e-9:
                        rel = np.array([1.0, 0.0], dtype=float)
                pos[i] = target_pos[h] + normalize(rel) * floor_radius

    return np.clip(pos, scn.map_min, scn.map_max)


def enforce_absolute_hard_target_band(pos, old_pos, target_pos, scn, states):
    """Final non-bypassable hard-band clamp. This is applied after all motion/target updates.
    It enforces the absolute inner band regardless of state-specific soft behavior.
    """
    out = np.clip(pos.copy(), scn.map_min, scn.map_max)
    hard_floor = hard_safety_standoff_radius(scn) + max(float(getattr(scn, "hard_standoff_tolerance", 0.0)), 0.0)
    for i in range(len(out)):
        if states[i] == STATE_RESUPPLY:
            continue
        for h in range(len(target_pos)):
            rel = out[i] - target_pos[h]
            d = np.linalg.norm(rel)
            if d < hard_floor:
                if d < 1e-9:
                    rel = normalize(old_pos[i] - target_pos[h])
                    if np.linalg.norm(rel) < 1e-9:
                        rel = np.array([1.0, 0.0], dtype=float)
                out[i] = target_pos[h] + normalize(rel) * hard_floor
    return np.clip(out, scn.map_min, scn.map_max)


def longest_consecutive_true(arr):
    longest = 0
    current = 0
    for val in arr:
        if val:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def leader_candidate_scores(
    battery,
    states,
    positions,
    current_target_pos,
    assigned_target,
    local_memory_pos,
    local_memory_age,
    scn,
    leader_usage_counts=None,
):
    active = np.where((states != STATE_RETURN) & (states != STATE_RESUPPLY) & (states != STATE_LOITER))[0]
    if len(active) == 0:
        active = np.arange(len(battery))

    mode = str(scn.leader_selection_mode).lower()
    scores = {}

    for i in active:
        if mode == "highest_battery_active":
            scores[int(i)] = -float(battery[i])
            continue

        if mode == "closest_to_target_with_energy":
            dist_to_supply = np.min(np.linalg.norm(scn.supply_points - positions[i], axis=1))
            reserve_needed = scn.return_energy_factor * dist_to_supply * scn.battery_consumption_per_step
            dynamic_margin = dynamic_return_energy_margin(positions[i], scn)
            energy_penalty = 1e6 if battery[i] < reserve_needed + dynamic_margin else 0.0

            if assigned_target[i] >= 0:
                target_idx = assigned_target[i]
                target_point = current_target_pos[target_idx]
            else:
                known = np.where(local_memory_age[i] <= scn.target_memory_steps)[0]
                if len(known) > 0:
                    d_mem = np.linalg.norm(local_memory_pos[i, known, :] - positions[i][None, :], axis=1)
                    target_idx = int(known[np.argmin(d_mem)])
                    target_point = local_memory_pos[i, target_idx]
                else:
                    d_all = np.linalg.norm(current_target_pos - positions[i][None, :], axis=1)
                    target_point = current_target_pos[int(np.argmin(d_all))]
            usage_penalty = 0.0
            if leader_usage_counts is not None and len(active) > 0:
                active_idx = np.asarray(active, dtype=int)
                active_usage = leader_usage_counts[active_idx].astype(float)
                usage_min = float(np.min(active_usage))
                usage_max = float(np.max(active_usage))
                usage_gap = max(float(leader_usage_counts[i]) - usage_min, 0.0)
                usage_den = max(usage_max - usage_min, 1.0)
                usage_penalty = scn.leader_usage_penalty_gain * usage_gap / usage_den
                if float(leader_usage_counts[i]) <= usage_min + 1e-9:
                    usage_penalty -= 0.10 * scn.leader_usage_penalty_gain
            scores[int(i)] = float(np.linalg.norm(target_point - positions[i]) + energy_penalty + usage_penalty)
            continue

        scores[int(i)] = float(battery[i])

    return active.astype(int), scores

def choose_leader_index(
    battery,
    states,
    positions,
    current_target_pos,
    assigned_target,
    local_memory_pos,
    local_memory_age,
    scn,
    prev_leader_idx=None,
    leader_hold_steps=0,
    leader_usage_counts=None,
):
    """Lider seçimi + histerezis."""
    active, scores = leader_candidate_scores(
        battery,
        states,
        positions,
        current_target_pos,
        assigned_target,
        local_memory_pos,
        local_memory_age,
        scn,
        leader_usage_counts=leader_usage_counts,
    )

    best_idx = min(scores, key=scores.get)
    mode = str(scn.leader_selection_mode).lower()

    if prev_leader_idx is None or prev_leader_idx not in scores:
        return int(best_idx), 0

    if leader_hold_steps < scn.leader_min_hold_steps:
        return int(prev_leader_idx), leader_hold_steps + 1

    best_score = scores[int(best_idx)]
    current_score = scores[int(prev_leader_idx)]
    margin = scn.leader_hysteresis_battery_margin if mode in ("lowest_battery_active", "highest_battery_active") else scn.leader_hysteresis_distance_margin

    if current_score <= best_score + margin:
        return int(prev_leader_idx), leader_hold_steps + 1

    return int(best_idx), 0


def build_formation_offsets(n_followers, mode, spacing_long, spacing_lat, arc_radius, arc_angle_deg):
    offsets = []
    mode = str(mode).upper()

    if n_followers <= 0:
        return offsets

    if mode == "V":
        for slot in range(n_followers):
            row = slot // 2 + 1
            side = -1.0 if slot % 2 == 0 else 1.0
            offsets.append(np.array([-row * spacing_long, side * row * spacing_lat], dtype=float))
    else:
        arc_angle = np.deg2rad(arc_angle_deg)
        angles = np.linspace(-arc_angle / 2.0, arc_angle / 2.0, n_followers)
        for ang in angles:
            offsets.append(
                np.array(
                    [
                        -arc_radius * np.cos(ang),
                        arc_radius * np.sin(ang),
                    ],
                    dtype=float,
                )
            )

    return offsets


def world_from_leader_frame(leader_pos, forward, body_offset):
    lateral = perpendicular(forward)
    return leader_pos + body_offset[0] * forward + body_offset[1] * lateral


def initialize_swarm_state(scn):
    """
    Swarm directly starts in the selected formation.
    Leader starts at start_center and followers are placed on V/CRESCENT slots.
    """
    leader_idx = 0
    leader_pos = scn.start_center.copy()

    target_d = np.linalg.norm(scn.target_start - leader_pos[None, :], axis=1)
    nearest_target_idx = int(np.argmin(target_d))
    initial_forward = normalize(scn.target_start[nearest_target_idx] - leader_pos)
    if np.linalg.norm(initial_forward) < 1e-12:
        initial_forward = np.array([1.0, 0.0], dtype=float)

    positions = np.zeros((scn.n_uav, 2), dtype=float)
    velocities = np.zeros((scn.n_uav, 2), dtype=float)

    positions[leader_idx] = leader_pos
    velocities[leader_idx] = initial_forward * 0.6

    follower_ids = [i for i in range(scn.n_uav) if i != leader_idx]
    body_offsets = build_formation_offsets(
        len(follower_ids),
        scn.formation_mode,
        scn.formation_spacing_long,
        scn.formation_spacing_lat,
        scn.formation_arc_radius,
        scn.formation_arc_angle_deg,
    )

    for idx, body_offset in zip(follower_ids, body_offsets):
        positions[idx] = world_from_leader_frame(leader_pos, initial_forward, body_offset)
        velocities[idx] = initial_forward * 0.6

    positions = np.clip(positions, scn.map_min, scn.map_max)
    return positions, velocities, leader_idx


@dataclass
class Scenario:
    n_uav: int = 8
    n_targets: int = 3
    n_obstacles: int = 4
    n_supply: int = 3

    map_min: float = 0.0
    map_max: float = 120.0

    dt: float = 1.0
    total_steps: int = 160
    seed: int = 7

    # Kinematik
    uav_max_speed: float = 2.8
    uav_max_acc: float = 0.45

    # Fiziksel boyut modeli (tez-dostu soyut küçük sabit kanatlı İHA)
    wingspan_m: float = 2.4
    fuselage_length_m: float = 1.8
    safety_disk_radius_m: float = 2.3
    min_turn_radius_m: float = 18.0
    min_tracking_standoff_m: float = 12.0

    # Hedef hareketi
    target_speed_min: float = 0.6
    target_speed_max: float = 1.4

    # Algılama / takip
    detect_radius: float = 16.0
    confirm_radius: float = 18.0
    confirm_steps_required: int = 4
    target_memory_steps: int = 30

    # Ayırma / haberleşme
    safe_distance: float = 5.5
    neighbor_radius: float = 18.0
    communication_radius: float = 32.0
    obstacle_margin: float = 3.0

    # Keşif
    cover_grid_size: float = 8.0
    search_noise: float = 0.08

    # Enerji
    battery_capacity: float = 260.0
    battery_low_threshold: float = 0.28
    battery_consumption_per_step: float = 1.6
    resupply_radius: float = 6.5
    resupply_wait_steps: int = 5
    return_energy_margin: float = 30.0
    return_energy_margin_distance_gain: float = 0.10
    return_energy_margin_far_bonus: float = 7.2
    return_energy_margin_cap: float = 42.0
    return_energy_factor: float = 1.30

    # Davranış ölçekleri
    track_cover_scale: float = 0.28
    confirm_cover_scale: float = 0.00

    # Lider seçimi
    leader_selection_mode: str = "closest_to_target_with_energy"
    # options:
    #   "lowest_battery_active"
    #   "highest_battery_active"
    #   "closest_to_target_with_energy"

    # Formation
    formation_enabled: bool = True
    formation_mode: str = "V"   # "V" or "CRESCENT"
    formation_spacing_long: float = 5.8
    formation_spacing_lat: float = 4.9
    formation_arc_radius: float = 12.0
    formation_arc_angle_deg: float = 90.0

    # Görev-durumuna göre formasyon politikası
    # SEARCH: daha belirgin formasyon
    # TRACK : daha gevşek formasyon
    # CONFIRM: formasyon yerine hedef çevresi ring dizilimi baskın
    formation_search_blend: float = 0.88
    formation_track_blend: float = 0.22
    formation_confirm_blend: float = 0.00

    # Engel yakınında iki kademeli formasyon gevşetme
    formation_relax_medium_threshold: float = 0.60
    formation_relax_high_threshold: float = 1.00
    formation_relax_medium_scale: float = 0.30
    formation_relax_min_scale: float = 0.00

    # Lider histerezisi
    leader_min_hold_steps: int = 12
    leader_hysteresis_distance_margin: float = 4.0
    leader_hysteresis_battery_margin: float = 12.0

    # SEARCH davranışını tamamen serbest bırakmamak için yönlendirme
    search_guidance_gain: float = 1.14
    search_guidance_blend: float = 0.70

    # v69: keep a tiny exploratory reserve even in target-rich phases
    search_reserve_agents: int = 2
    search_reserve_confirm_floor: int = 3
    search_reserve_min_battery_frac: float = 0.42
    search_reserve_min_track_distance: float = 18.0

    # v56: modüler SEARCH keşif motoru (PSO-esintili waypoint üretimi)
    exploration_mode: str = "pso_search"
    exploration_waypoint_refresh_steps: int = 8
    exploration_frontier_weight: float = 1.18
    exploration_recent_heat_avoid_weight: float = 0.95
    exploration_component_spread_weight: float = 0.72
    exploration_memory_pull_weight: float = 0.35
    exploration_pso_inertia: float = 0.58
    exploration_pso_c1: float = 0.90
    exploration_pso_c2: float = 1.08
    exploration_pso_jitter: float = 0.03
    exploration_force_gain: float = 0.72
    exploration_max_track_acquire_dist_scale: float = 1.05
    exploration_visible_track_acquire_dist_scale: float = 1.30
    exploration_grid_center_pull: float = 0.85

    # Sert güvenlik / enerji FSM ayarları
    hard_obstacle_buffer: float = 1.0
    energy_obstacle_reserve: float = 22.0
    early_return_factor: float = 1.36
    low_battery_return_fraction: float = 0.25
    return_hysteresis_steps: int = 3
    energy_state_search_scale: float = 1.00
    energy_state_track_scale: float = 1.15
    energy_state_confirm_scale: float = 1.30
    energy_state_return_scale: float = 0.40
    energy_state_resupply_scale: float = 0.00
    energy_state_loiter_scale: float = 0.18
    loiter_max_speed: float = 0.70
    loiter_drag: float = 0.68
    loiter_supply_blend: float = 0.18
    loiter_penalty_free_steps: int = 40
    loiter_penalty_gain: float = 0.36
    confirm_need_saturation_steps: int = 8
    confirm_need_soft_factor: float = 0.20
    confirm_overservice_penalty_gain: float = 0.28

    # Proaktif ikmal / alt-lider koordinasyonu
    proactive_supply_radius: float = 23.0
    proactive_resupply_factor_search: float = 1.18
    proactive_resupply_factor_engaged: float = 1.20
    post_resupply_join_radius: float = 65.0
    subleader_memory_bias: float = 0.80

    # Süreklilik / parçalanma odaklı ek ayarlar
    small_component_threshold: int = 2
    component_rejoin_strength: float = 1.06
    proximity_quality_weight: float = 1.20
    smooth_distance_quality_weight: float = 0.95
    continuity_quality_weight: float = 1.40

    # v10: çok hedefli görev dağıtımı / confirm dengesi / sert standoff
    hard_standoff_margin: float = 2.20
    enable_confirm_soft_band: bool = False
    hard_confirm_inner_band_m: float = 10.5
    confirm_soft_band_projection_margin: float = 0.35
    confirm_soft_band_max_steps: int = 4
    confirm_soft_band_min_battery_frac: float = 0.42
    confirm_soft_band_max_uav: int = 1
    confirm_soft_band_local_density_radius: float = 10.0
    confirm_soft_band_max_neighbors: int = 1
    confirm_soft_band_obstacle_clearance: float = 2.5
    hard_projection_passes: int = 5
    hard_standoff_tolerance: float = 1e-3
    hard_standoff_violation_weight: float = 250.0
    confirm_required_uav: int = 2
    confirm_support_radius: float = 18.0
    target_balance_weight: float = 2.75
    target_confirm_need_weight: float = 2.50
    target_track_need_weight: float = 1.05
    target_unconfirmed_bonus: float = 0.80
    target_confirm_deficit_gain: float = 1.46
    zero_confirm_recovery_trigger_track_steps: int = 20
    zero_confirm_recovery_gain: float = 2.35
    zero_confirm_recovery_load_boost: float = 1.15
    zero_confirm_recovery_hint_bonus: float = 1.55
    zero_confirm_recovery_quota_gain: float = 1.75
    zero_confirm_recovery_candidate_gain: float = 2.10
    loiter_zero_confirm_redirect_bonus: float = 1.20
    zero_confirm_recovery_loiter_min_battery_factor: float = 1.20
    global_zero_confirm_focus_bonus: float = 0.95
    global_zero_confirm_trigger_score: float = 0.90
    global_zero_confirm_assign_bonus: float = 1.25
    global_zero_confirm_loiter_bonus: float = 1.55
    global_zero_confirm_search_pull_bonus: float = 0.85
    confirm_debt_trigger_track_steps: int = 14
    confirm_debt_max_confirm_steps: int = 8
    confirm_debt_escalation_gain: float = 1.65
    confirm_debt_hint_bonus: float = 1.35
    confirm_debt_load_gain: float = 1.62

    # role-aware energy FSM
    role_return_factor_leader: float = 0.88
    role_return_factor_confirm_reserved: float = 0.96
    role_return_factor_track: float = 0.90
    role_return_factor_search: float = 0.95
    proactive_return_softening_track: float = 0.78
    track_close_return_softening: float = 0.72
    track_close_proactive_softening: float = 0.78
    track_close_return_band: float = 5.5
    track_useful_return_relax: float = 0.07
    track_visible_return_relax: float = 0.09

    # RETURN kısıtlama / confirm rezervasyonu
    max_simultaneous_return_per_component: int = 1
    confirm_reservation_slack_steps: int = 10

    # Confirm credit / stale reservation / loiter limit / state hysteresis
    confirm_credit_required: float = 4.0
    confirm_credit_gain_full: float = 1.00
    confirm_credit_gain_partial: float = 0.48
    confirm_credit_visible_gain: float = 0.34
    confirm_credit_gain_single_near: float = 0.54
    confirm_credit_single_memory_gain: float = 0.95
    confirm_credit_single_visible_sequence_gain: float = 0.48
    confirm_credit_single_commit_boost: float = 0.55
    confirm_credit_window_steps: int = 6
    confirm_credit_window_gain: float = 0.44
    confirm_credit_temporal_proximity_gain: float = 0.42
    confirm_credit_decay_idle: float = 0.05
    confirm_credit_decay_active: float = 0.015
    confirm_credit_memory_bonus: float = 0.34
    reservation_stale_steps_limit: int = 5
    reservation_progress_epsilon: float = 0.45
    reservation_credit_gain_epsilon: float = 0.08
    reservation_release_cooldown_steps: int = 4
    max_loiter_per_component: int = 1
    max_loiter_per_target: int = 2
    max_loiter_steps: int = 2
    loiter_min_hold_steps: int = 2
    loiter_release_cooldown_steps: int = 1
    return_min_hold_steps: int = 4
    return_release_cooldown_steps: int = 6
    target_quota_underfill_gain: float = 2.85
    target_quota_overfill_penalty: float = 1.05
    target_confirm_credit_bias: float = 4.10
    target_low_confirm_bonus_gain: float = 4.70
    target_low_confirm_hard_bias: float = 5.55
    target_low_confirm_load_bonus: float = 2.45
    target_min_confirm_priority_bonus: float = 1.95
    target_zero_confirm_priority_bonus: float = 5.55
    target_zero_confirm_load_boost: float = 3.70
    target_confirm_gap_load_gain: float = 1.05
    target_hint_service_gap_weight: float = 0.72
    target_hint_zero_confirm_bonus: float = 0.80
    confirm_commit_credit_ratio: float = 0.76
    confirm_commit_support_radius: float = 16.5
    confirm_commit_min_support: int = 1
    confirm_commit_max_uav: int = 1
    confirm_commit_window_bonus: float = 0.25
    search_reinject_same_target_steps: int = 6
    search_reinject_credit_floor_ratio: float = 0.45
    search_reinject_max_per_target: int = 1
    search_reinject_overload_margin: float = 0.50
    search_secondary_sweep_radius: float = 10.5
    search_secondary_sweep_blend: float = 0.72
    search_reinject_recent_heat_threshold: float = 5.0
    coverage_recent_decay: float = 0.94
    coverage_recent_weight: float = 2.20
    # v25: güçlendirilmiş hedef seçimi / güvenli loiter holding / yumuşatılmış standoff
    confirm_commit_hold_steps: int = 4
    confirm_commit_cooldown_steps: int = 6
    min_target_service_steps: int = 6
    track_search_hysteresis_steps: int = 3
    track_search_hysteresis_memory_steps: int = 5
    track_search_hysteresis_dist_scale: float = 1.25
    min_confirm_service_steps: int = 10
    target_switch_stickiness_bonus: float = 1.02
    confirm_target_stickiness_bonus: float = 1.86
    min_target_credit_hold_ratio: float = 0.42
    dist_relax_band_multiplier: float = 1.35
    near_target_return_relax: float = 0.05
    hard_return_floor: float = 0.76
    near_target_pull_gain: float = 1.35
    low_confirm_pull_gain: float = 0.24
    zero_confirm_pull_gain: float = 0.18
    low_confirm_pull_gain: float = 0.24
    zero_confirm_pull_gain: float = 0.18
    mid_target_pull_gain: float = 1.05
    visibility_radius_scale: float = 1.15
    visibility_min_team: int = 1
    visibility_bonus_weight: float = 0.18
    visibility_drop_penalty_weight: float = 0.30
    standoff_violation_weight: float = 1.50
    target_hint_visibility_weight: float = 0.60
    target_hint_freshness_weight: float = 0.34
    target_hint_distance_weight: float = 1.00
    target_hint_low_confirm_weight: float = 0.72
    target_hint_visible_contact_bonus: float = 0.20
    loiter_hold_radius: float = 8.5
    standoff_soft_band: float = 4.5
    standoff_tangent_gain: float = 0.42
    standoff_gain_cap: float = 14.0
    task_floor_coverage_ratio: float = 0.43
    task_floor_confirmed_observations: float = 36.0
    task_floor_tracking_continuity: float = 0.060
    task_floor_visibility_quality: float = 0.58
    task_floor_penalty_coverage_gain: float = 2.20
    task_floor_penalty_confirm_gain: float = 0.75
    task_floor_penalty_continuity_gain: float = 36.0
    task_floor_penalty_visibility_gain: float = 13.0
    completed_target_color: str = "limegreen"
    completed_target_edge_color: str = "black"
    completed_target_alpha: float = 0.42
    active_target_alpha: float = 0.95
    completed_target_marker: str = "s"
    active_target_marker: str = "^"
    completed_target_label_text: str = "DONE / TAMAMLANDI"
    leader_usage_penalty_gain: float = 6.00

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        center_value = (self.map_min + self.map_max) / 2.0
        self.start_center = np.array([center_value, center_value], dtype=float)

        # Fiziksel türetilmiş emniyetler
        self.min_lateral_clearance_m = 2.0 * self.wingspan_m
        self.min_longitudinal_clearance_m = 3.0 * self.fuselage_length_m

        self.formation_spacing_lat = max(self.formation_spacing_lat, self.min_lateral_clearance_m)
        self.formation_spacing_long = max(self.formation_spacing_long, self.min_longitudinal_clearance_m)

        self.safe_distance = max(self.safe_distance, 2.0 * self.safety_disk_radius_m + 0.5)
        self.hard_confirm_inner_band_m = min(self.hard_confirm_inner_band_m, self.min_tracking_standoff_m - 0.25)
        self.detect_radius = max(self.detect_radius, self.min_tracking_standoff_m + 2.0)
        self.confirm_radius = max(self.confirm_radius, self.min_tracking_standoff_m + 4.0)

        max_lat_acc = (self.uav_max_speed ** 2) / max(self.min_turn_radius_m, 1e-6)
        self.uav_max_acc = min(self.uav_max_acc, max_lat_acc)

        self.target_start = self.rng.uniform(
            self.map_min + 20, self.map_max - 20, size=(self.n_targets, 2)
        )

        target_angles = self.rng.uniform(0.0, 2.0 * np.pi, size=self.n_targets)
        target_speeds = self.rng.uniform(self.target_speed_min, self.target_speed_max, size=self.n_targets)
        self.target_vel = np.column_stack((np.cos(target_angles), np.sin(target_angles))) * target_speeds[:, None]

        self.obstacle_centers = self.rng.uniform(
            self.map_min + 15, self.map_max - 15, size=(self.n_obstacles, 2)
        )
        self.obstacle_radii = self.rng.uniform(6.0, 11.0, size=self.n_obstacles)

        self.supply_points = self.rng.uniform(
            self.map_min + 10, self.map_max - 10, size=(self.n_supply, 2)
        )

        self.n_grid = int((self.map_max - self.map_min) / self.cover_grid_size)


def update_targets(target_pos, target_vel, scn: Scenario):
    target_pos = target_pos + target_vel * scn.dt
    target_pos, target_vel = bounce_positions(target_pos, target_vel, scn.map_min, scn.map_max)
    return target_pos, target_vel


def obstacle_force(pos, scn: Scenario, guide_dir=None):
    """Obstacle avoidance with radial repulsion + tangential curl around obstacles."""
    force = np.zeros(2)
    if guide_dir is None or np.linalg.norm(guide_dir) < 1e-12:
        guide_dir = np.array([1.0, 0.0], dtype=float)
    guide_dir = normalize(guide_dir)

    for center, radius in zip(scn.obstacle_centers, scn.obstacle_radii):
        vec = pos - center
        dist = np.linalg.norm(vec)
        safe_r = radius + scn.obstacle_margin
        influence_r = safe_r + 14.0
        if dist >= influence_r:
            continue

        radial = normalize(vec)
        tangent_left = normalize(perpendicular(radial))
        tangent_right = -tangent_left
        tan_left_score = np.dot(tangent_left, guide_dir)
        tan_right_score = np.dot(tangent_right, guide_dir)
        tangent = tangent_left if tan_left_score >= tan_right_score else tangent_right

        strength = max(influence_r - dist, 0.0) / max(influence_r - safe_r, 1e-9)
        repulse_gain = 1.2 + 2.8 * strength
        curl_gain = 1.2 + 4.0 * strength
        if dist < safe_r + 1.0:
            repulse_gain += 2.0
        force += repulse_gain * radial + curl_gain * tangent

    return force


def orbit_vector_field(pos, center, desired_radius, clockwise=False):
    """Tangential vector field for continuous encirclement without discrete ring slots."""
    rel = pos - center
    dist = np.linalg.norm(rel)
    if dist < 1e-12:
        rel = np.array([1.0, 0.0], dtype=float)
        dist = 1.0
    radial_out = normalize(rel)
    tangent = normalize(perpendicular(radial_out))
    if clockwise:
        tangent = -tangent

    radius_error = (desired_radius - dist) / max(desired_radius, 1e-9)
    radial_correction = -radial_out * radius_error
    return normalize(0.85 * tangent + 0.75 * radial_correction)


def component_memory_sync(component_indices, local_memory_pos, local_memory_age, scn):
    """Share freshest historical intelligence inside each communication component."""
    for h in range(local_memory_age.shape[1]):
        comp_ages = local_memory_age[component_indices, h]
        freshest_local = int(np.argmin(comp_ages))
        freshest_age = int(comp_ages[freshest_local])
        if freshest_age <= scn.target_memory_steps:
            src_idx = int(component_indices[freshest_local])
            local_memory_pos[component_indices, h, :] = local_memory_pos[src_idx, h, :]
            local_memory_age[component_indices, h] = freshest_age


def assign_slots_hungarian(agent_indices, target_points, positions):
    """Stable slot assignment that minimizes criss-cross via Hungarian matching."""
    if len(agent_indices) == 0:
        return {}
    target_points = np.asarray(target_points, dtype=float)
    agent_pos = positions[np.asarray(agent_indices, dtype=int)]
    cost = np.linalg.norm(agent_pos[:, None, :] - target_points[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    return {int(agent_indices[r]): target_points[c] for r, c in zip(rows, cols)}


def coverage_force(pos, coverage_heat, scn: Scenario, recent_heat=None, recent_weight=0.0):
    gx = int((pos[0] - scn.map_min) // scn.cover_grid_size)
    gy = int((pos[1] - scn.map_min) // scn.cover_grid_size)
    gx = np.clip(gx, 0, scn.n_grid - 1)
    gy = np.clip(gy, 0, scn.n_grid - 1)

    best_score = None
    best_cell_center = None

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            nx = gx + dx
            ny = gy + dy
            if 0 <= nx < scn.n_grid and 0 <= ny < scn.n_grid:
                score = float(coverage_heat[nx, ny])
                if recent_heat is not None:
                    score += float(recent_weight) * float(recent_heat[nx, ny])
                if best_score is None or score < best_score:
                    best_score = score
                    cx = scn.map_min + (nx + 0.5) * scn.cover_grid_size
                    cy = scn.map_min + (ny + 0.5) * scn.cover_grid_size
                    best_cell_center = np.array([cx, cy], dtype=float)

    if best_cell_center is None:
        return np.zeros(2)

    return normalize(best_cell_center - pos)


def target_vector(pos, target_pos, target_vel, desired_range=8.0):
    rel = target_pos - pos
    dist = np.linalg.norm(rel)

    if dist < 1e-12:
        return np.zeros(2)

    pursuit = normalize(rel + 1.5 * target_vel)
    if dist > desired_range:
        return pursuit

    tangent = normalize(np.array([-rel[1], rel[0]]))
    return 0.65 * tangent - 0.35 * normalize(rel)


def return_force(pos, supply_points):
    idx = nearest_point_idx(pos, supply_points)
    return normalize(supply_points[idx] - pos), idx


def loiter_force(pos, anchor, supply_points, supply_blend=0.18):
    hold_vec = anchor - pos
    hold_dir = normalize(hold_vec) if np.linalg.norm(hold_vec) > 1e-9 else np.zeros(2, dtype=float)
    supply_dir, _ = return_force(pos, supply_points)
    if np.linalg.norm(hold_dir) < 1e-9:
        return 0.25 * supply_dir
    return blend_vectors(hold_dir, supply_dir, supply_blend)


def holding_pattern_anchor(pos, supply_points, scn, slot_id=0):
    supply_idx = nearest_point_idx(pos, supply_points)
    base = supply_points[supply_idx]
    ang = 0.75 * float(slot_id) + 0.45 * float(supply_idx)
    radius = scn.resupply_radius + scn.loiter_hold_radius
    anchor = base + np.array([np.cos(ang), np.sin(ang)], dtype=float) * radius
    return np.clip(anchor, scn.map_min, scn.map_max)


def count_low_battery_entries(battery_traj, threshold):
    low_mask = battery_traj <= threshold
    if low_mask.shape[0] <= 1:
        return int(np.sum(low_mask))
    entries = (~low_mask[:-1] & low_mask[1:])
    return int(np.sum(entries))


def blend_vectors(a, b, alpha):
    """
    alpha=0 => only a
    alpha=1 => only b
    """
    return normalize((1.0 - alpha) * a + alpha * b)


def standoff_force(pos, target_pos, min_range, gain=7.0, soft_band=3.5, target_vel=None, tangent_gain=0.35, gain_cap=12.0):
    """Smoothed standoff force: softer far away, stronger only when truly inside the barrier."""
    rel = pos - target_pos
    dist = np.linalg.norm(rel)
    if dist < 1e-12:
        radial = np.array([1.0, 0.0], dtype=float)
        dist = 1e-12
    else:
        radial = normalize(rel)

    if dist >= min_range + soft_band:
        return np.zeros(2)

    outer_ratio = clamp01((min_range + soft_band - dist) / max(soft_band, 1e-9))
    smooth_outer = outer_ratio * outer_ratio * (3.0 - 2.0 * outer_ratio)
    hard_violation = max(min_range - dist, 0.0) / max(min_range, 1e-9)
    radial_gain = gain * (0.40 * smooth_outer + 1.60 * (hard_violation ** 2))
    radial_force = radial * min(radial_gain, gain_cap)

    tangent_force = np.zeros(2, dtype=float)
    if target_vel is not None and np.linalg.norm(target_vel) > 1e-9:
        tangent = normalize(perpendicular(radial))
        if np.dot(tangent, normalize(target_vel)) < 0.0:
            tangent = -tangent
        tangent_force = tangent_gain * smooth_outer * tangent

    return radial_force + tangent_force


def search_guidance_force(pos, local_memory_pos_i, local_memory_age_i, scn: "Scenario"):
    """SEARCH modunda tamamen serbest gezinmeyi azaltmak için hedefe-doğru keşif kuvveti."""
    known = np.where(local_memory_age_i <= scn.target_memory_steps)[0]
    if len(known) > 0:
        d_mem = np.linalg.norm(local_memory_pos_i[known, :] - pos[None, :], axis=1)
        chosen = int(known[np.argmin(d_mem)])
        return normalize(local_memory_pos_i[chosen] - pos)

    d_start = np.linalg.norm(scn.target_start - pos[None, :], axis=1)
    chosen = int(np.argmin(d_start))
    return normalize(scn.target_start[chosen] - pos)


def secondary_search_force(pos, target_pos, target_vel, phase_seed, scn: "Scenario"):
    """Quota dışı TRACK ajanlarını hedef çevresinde hafif sweep SEARCH davranışına iter."""
    rel = pos - target_pos
    dist = np.linalg.norm(rel)
    if dist < 1e-9:
        rel = np.array([1.0, 0.0], dtype=float)
        dist = 1.0

    desired = max(effective_standoff_radius(scn) + scn.search_secondary_sweep_radius, 1.12 * scn.detect_radius)
    clockwise = bool(int(phase_seed) % 2)
    orbit = orbit_vector_field(pos, target_pos, desired, clockwise=clockwise)
    radial_out = normalize(rel)
    radial_term = radial_out if dist < desired else -0.30 * radial_out
    drift = normalize(target_vel) if np.linalg.norm(target_vel) > 1e-9 else np.zeros(2, dtype=float)
    return normalize(0.58 * orbit + 0.27 * radial_term + 0.15 * drift)


def phase_specific_formation_mode(state, scn):
    if state == STATE_SEARCH:
        return scn.formation_mode
    if state == STATE_TRACK:
        return scn.formation_mode
    return None


def simulate_swarm_fsm(weights, scn: Scenario):
    weights = np.asarray(weights, dtype=float)
    (
        w_sep, w_align, w_coh, w_target, w_obst,
        w_cover, w_mission, w_noise, w_return, w_orbit, w_form
    ) = weights

    # Deterministic per evaluation: archive score, representative score and summary must match.
    rng = np.random.default_rng(scn.seed + 99)

    # Doğrudan formasyonla başlat
    uav_pos, uav_vel, initial_leader_idx = initialize_swarm_state(scn)

    target_pos = scn.target_start.copy()
    target_vel = scn.target_vel.copy()

    battery = np.full(scn.n_uav, scn.battery_capacity, dtype=float)
    resupply_timer = np.zeros(scn.n_uav, dtype=int)

    coverage_heat = np.zeros((scn.n_grid, scn.n_grid), dtype=float)
    recent_coverage_heat = np.zeros((scn.n_grid, scn.n_grid), dtype=float)

    local_memory_pos = np.repeat(target_pos[None, :, :], scn.n_uav, axis=0).copy()
    local_memory_age = np.full((scn.n_uav, scn.n_targets), scn.target_memory_steps + 1, dtype=int)

    detection_count = np.zeros((scn.n_targets, scn.total_steps), dtype=int)
    confirm_counter = np.zeros(scn.n_targets, dtype=int)
    target_confirmed_ever = np.zeros(scn.n_targets, dtype=bool)
    target_completed_history = np.zeros((scn.total_steps, scn.n_targets), dtype=bool)
    target_completion_step = np.full(scn.n_targets, -1, dtype=int)

    uav_traj = np.zeros((scn.total_steps, scn.n_uav, 2))
    target_traj = np.zeros((scn.total_steps, scn.n_targets, 2))
    state_traj = np.zeros((scn.total_steps, scn.n_uav), dtype=int)
    battery_traj = np.zeros((scn.total_steps, scn.n_uav), dtype=float)
    assigned_target_traj = np.full((scn.total_steps, scn.n_uav), -1, dtype=int)
    component_count_traj = np.zeros(scn.total_steps, dtype=int)
    leader_idx_traj = np.full(scn.total_steps, -1, dtype=int)
    leader_usage_counts = np.zeros(scn.n_uav, dtype=int)

    # Hedef mesafe logları
    leader_target_distance_log = np.full(scn.total_steps, np.nan, dtype=float)
    avg_tracker_target_distance_log = np.full(scn.total_steps, np.nan, dtype=float)
    min_uav_target_distance_log = np.full(scn.total_steps, np.nan, dtype=float)
    target_track_steps = np.zeros(scn.n_targets, dtype=int)
    target_confirm_steps = np.zeros(scn.n_targets, dtype=int)
    target_min_distance = np.full(scn.n_targets, np.inf, dtype=float)

    total_distance = 0.0
    collision_penalty = 0.0
    obstacle_penalty = 0.0
    isolation_penalty = 0.0
    battery_penalty = 0.0
    state_switch_penalty = 0.0
    fragmentation_penalty = 0.0
    standoff_penalty = 0.0
    hard_standoff_penalty = 0.0
    hard_standoff_breach_count = 0
    hard_min_target_distance = np.inf
    dead_battery_prev = np.zeros(scn.n_uav, dtype=bool)

    prev_states = np.full(scn.n_uav, STATE_SEARCH, dtype=int)
    prev_states[initial_leader_idx] = STATE_SEARCH
    current_leader_idx = int(initial_leader_idx)
    leader_hold_steps = 0
    return_lock = np.zeros(scn.n_uav, dtype=int)
    confirm_reserved_target_for_uav = np.full(scn.n_uav, -1, dtype=int)
    confirm_reservation_timer = np.zeros(scn.n_uav, dtype=int)
    confirm_reservation_stale_steps = np.zeros(scn.n_targets, dtype=int)
    confirm_reservation_prev_mean_dist = np.full(scn.n_targets, np.inf, dtype=float)
    target_confirm_credit = np.zeros(scn.n_targets, dtype=float)
    target_observation_memory = np.zeros(scn.n_targets, dtype=float)
    target_reservation_release_cooldown = np.zeros(scn.n_targets, dtype=int)
    target_commit_cooldown = np.zeros(scn.n_targets, dtype=int)
    target_confirm_credit_log = np.zeros((scn.total_steps, scn.n_targets), dtype=float)
    confirm_commit_hold_timer = np.zeros(scn.n_uav, dtype=int)
    confirm_commit_target_for_uav = np.full(scn.n_uav, -1, dtype=int)
    target_visible_streak = np.zeros(scn.n_targets, dtype=int)
    target_max_visible_streak = np.zeros(scn.n_targets, dtype=int)
    target_visibility_breaks = np.zeros(scn.n_targets, dtype=int)
    loiter_anchor = uav_pos.copy()
    loiter_step_counter = np.zeros(scn.n_uav, dtype=int)
    return_priority = np.zeros(scn.n_uav, dtype=int)  # 0:none, 1:opportunistic, 2:hard bypass
    hard_return_thresholds = np.zeros(scn.n_uav, dtype=float)
    return_hold_timer = np.zeros(scn.n_uav, dtype=int)
    return_release_cooldown = np.zeros(scn.n_uav, dtype=int)
    loiter_hold_timer = np.zeros(scn.n_uav, dtype=int)
    loiter_release_cooldown = np.zeros(scn.n_uav, dtype=int)
    same_target_steps = np.zeros(scn.n_uav, dtype=int)
    prev_assigned_target = np.full(scn.n_uav, -1, dtype=int)
    target_service_hold_timer = np.zeros(scn.n_uav, dtype=int)
    target_service_lock = np.full(scn.n_uav, -1, dtype=int)
    track_search_drop_hold_timer = np.zeros(scn.n_uav, dtype=int)
    confirm_service_hold_timer = np.zeros(scn.n_uav, dtype=int)
    confirm_service_lock = np.full(scn.n_uav, -1, dtype=int)
    soft_confirm_band_timer = np.zeros(scn.n_uav, dtype=int)

    # v56 exploration memory
    search_waypoints = uav_pos.copy()
    search_waypoint_age = np.zeros(scn.n_uav, dtype=int)
    search_waypoint_vel = np.zeros((scn.n_uav, 2), dtype=float)
    search_pbest = uav_pos.copy()
    search_pbest_score = np.full(scn.n_uav, -1e18, dtype=float)

    for t in range(scn.total_steps):
        pre_step_safe_pos = apply_hard_safety_projection(
            uav_pos, uav_pos, target_pos, scn, prev_assigned_target, prev_states, battery, soft_confirm_band_timer
        )
        pre_step_safe_pos = enforce_absolute_hard_target_band(pre_step_safe_pos, uav_pos, target_pos, scn, prev_states)
        pre_step_shift = pre_step_safe_pos - uav_pos
        pre_step_move = np.linalg.norm(pre_step_shift, axis=1)
        if np.any(pre_step_move > 1e-9):
            uav_pos = pre_step_safe_pos
            uav_vel = np.where(
                pre_step_move[:, None] > 1e-9,
                pre_step_shift / max(scn.dt, 1e-9),
                uav_vel,
            )

        uav_traj[t] = uav_pos
        target_traj[t] = target_pos
        battery_traj[t] = battery

        recent_coverage_heat *= scn.coverage_recent_decay
        for p in uav_pos:
            gx = int((p[0] - scn.map_min) // scn.cover_grid_size)
            gy = int((p[1] - scn.map_min) // scn.cover_grid_size)
            if 0 <= gx < scn.n_grid and 0 <= gy < scn.n_grid:
                coverage_heat[gx, gy] += 1.0
                recent_coverage_heat[gx, gy] += 1.0

        dist_to_targets = np.linalg.norm(uav_pos[:, None, :] - target_pos[None, :, :], axis=2)
        visible = dist_to_targets <= scn.detect_radius
        min_uav_target_distance_log[t] = float(np.min(dist_to_targets))
        hard_min_target_distance = min(hard_min_target_distance, float(np.min(dist_to_targets)))
        standoff_penalty += scn.standoff_violation_weight * float(np.sum(np.maximum(scn.min_tracking_standoff_m - dist_to_targets, 0.0)))
        hard_violation = np.maximum(hard_safety_standoff_radius(scn) - dist_to_targets, 0.0)
        hard_standoff_penalty += scn.hard_standoff_violation_weight * float(np.sum(hard_violation))
        hard_standoff_breach_count += int(np.sum(dist_to_targets < (hard_safety_standoff_radius(scn) - scn.hard_standoff_tolerance)))

        for h in range(scn.n_targets):
            target_min_distance[h] = min(target_min_distance[h], float(np.min(dist_to_targets[:, h])))

        components = build_components(uav_pos, scn.communication_radius)
        component_count_traj[t] = len(components)
        fragmentation_penalty += max(len(components) - 1, 0) * 0.02

        return_release_cooldown = np.maximum(return_release_cooldown - 1, 0)
        loiter_release_cooldown = np.maximum(loiter_release_cooldown - 1, 0)
        target_reservation_release_cooldown = np.maximum(target_reservation_release_cooldown - 1, 0)
        target_commit_cooldown = np.maximum(target_commit_cooldown - 1, 0)

        for h in range(scn.n_targets):
            visible_count = int(np.sum(visible[:, h]))
            detection_count[h, t] = visible_count

        confirmed_now = target_confirm_credit >= scn.confirm_credit_required
        critical_zero_confirm_target_idx = critical_zero_confirm_target(
            target_track_steps,
            target_confirm_steps,
            target_confirm_credit,
            confirmed_now,
            scn,
        )

        local_memory_age += 1
        for comp in components:
            for h in range(scn.n_targets):
                comp_visible = comp[visible[comp, h]]
                if len(comp_visible) > 0:
                    estimate = np.mean(
                        target_pos[h][None, :] + rng.normal(0.0, 0.5, size=(len(comp_visible), 2)),
                        axis=0
                    )
                    local_memory_pos[comp_visible, h, :] = estimate
                    local_memory_age[comp_visible, h] = 0
            component_memory_sync(comp, local_memory_pos, local_memory_age, scn)

        agent_component_id, comp_target_hint, comp_target_point, component_sizes, comp_seed_leaders = balanced_component_target_hints(
            components,
            visible,
            local_memory_pos,
            local_memory_age,
            uav_pos,
            target_pos,
            battery,
            prev_states,
            target_track_steps,
            target_confirm_steps,
            target_confirm_credit,
            confirmed_now,
            scn,
        )

        states = np.full(scn.n_uav, STATE_SEARCH, dtype=int)
        assigned_target = np.full(scn.n_uav, -1, dtype=int)
        search_reinject_target = np.full(scn.n_uav, -1, dtype=int)
        target_assign_loads = np.zeros(scn.n_targets, dtype=float)
        return_priority.fill(0)
        hard_return_thresholds.fill(0.0)

        for i in range(scn.n_uav):
            if resupply_timer[i] > 0:
                states[i] = STATE_RESUPPLY
                continue

            reserve_needed = estimate_return_energy(uav_pos[i], scn)
            low_fraction_threshold = scn.low_battery_return_fraction * scn.battery_capacity
            dist_supply = np.min(np.linalg.norm(scn.supply_points - uav_pos[i], axis=1))

            if return_lock[i] > 0:
                states[i] = STATE_RETURN
                return_lock[i] -= 1
                continue

            visible_targets = np.where(visible[i])[0]
            cid = int(agent_component_id[i]) if i < len(agent_component_id) else -1
            comp_hint = comp_target_hint.get(cid, -1)

            prev_target = int(prev_assigned_target[i])
            forced_target = -1

            def _target_still_relevant(hh):
                if hh < 0:
                    return False
                return bool(
                    (hh in visible_targets)
                    or (local_memory_age[i, hh] <= scn.target_memory_steps)
                    or (confirm_reserved_target_for_uav[i] == hh)
                    or (confirm_commit_hold_timer[i] > 0 and confirm_commit_target_for_uav[i] == hh)
                    or (target_confirm_credit[hh] >= scn.min_target_credit_hold_ratio * scn.confirm_credit_required)
                )

            if confirm_service_hold_timer[i] > 0 and confirm_service_lock[i] >= 0 and _target_still_relevant(int(confirm_service_lock[i])):
                forced_target = int(confirm_service_lock[i])
            elif target_service_hold_timer[i] > 0 and target_service_lock[i] >= 0 and _target_still_relevant(int(target_service_lock[i])):
                forced_target = int(target_service_lock[i])

            candidate_targets = []
            if len(visible_targets) > 0:
                candidate_targets.extend([int(h) for h in visible_targets])

            known_targets = np.where(local_memory_age[i] <= scn.target_memory_steps)[0]
            candidate_targets.extend([int(h) for h in known_targets])

            if comp_hint >= 0:
                candidate_targets.append(int(comp_hint))

            if confirm_reserved_target_for_uav[i] >= 0:
                candidate_targets.append(int(confirm_reserved_target_for_uav[i]))
            if confirm_commit_hold_timer[i] > 0 and confirm_commit_target_for_uav[i] >= 0:
                candidate_targets.append(int(confirm_commit_target_for_uav[i]))
            if forced_target >= 0:
                candidate_targets.append(int(forced_target))
            if critical_zero_confirm_target_idx >= 0 and battery[i] > scn.zero_confirm_recovery_loiter_min_battery_factor * low_fraction_threshold:
                candidate_targets.append(int(critical_zero_confirm_target_idx))

            if candidate_targets:
                best_target = -1
                best_score = -1e18
                seen = sorted(set(candidate_targets))
                filtered_seen = []
                for h in seen:
                    d_h = float(dist_to_targets[i, h])
                    direct_visible = bool(h in visible_targets)
                    max_acquire_dist = (
                        scn.exploration_visible_track_acquire_dist_scale * scn.detect_radius
                        if direct_visible
                        else scn.exploration_max_track_acquire_dist_scale * scn.detect_radius
                    )
                    if prev_states[i] == STATE_SEARCH and forced_target < 0 and d_h > max_acquire_dist:
                        continue
                    filtered_seen.append(h)
                seen = filtered_seen
                for h in seen:
                    need = target_need_value(h, target_track_steps, target_confirm_steps, confirmed_now, scn)
                    quota_term = assignment_quota_score(
                        h,
                        target_assign_loads,
                        target_track_steps,
                        target_confirm_steps,
                        target_confirm_credit,
                        confirmed_now,
                        scn,
                    )
                    service = target_service_state(
                        h,
                        target_track_steps,
                        target_confirm_steps,
                        target_confirm_credit,
                        confirmed_now,
                        scn,
                    )
                    score = need + quota_term - 0.03 * float(dist_to_targets[i, h])
                    score += 0.50 * service["confirm_gap_ratio"] + 0.34 * service["low_confirm_need"]
                    score += scn.low_confirm_pull_gain * service["low_confirm_need"]
                    score += scn.zero_confirm_pull_gain * service["zero_confirm"]
                    zc_recovery = zero_confirm_recovery_score(
                        h,
                        target_track_steps,
                        target_confirm_steps,
                        target_confirm_credit,
                        confirmed_now,
                        scn,
                    )
                    score += scn.zero_confirm_recovery_candidate_gain * zc_recovery
                    if prev_states[i] == STATE_LOITER:
                        score += scn.loiter_zero_confirm_redirect_bonus * zc_recovery
                    if critical_zero_confirm_target_idx >= 0 and h == critical_zero_confirm_target_idx:
                        score += scn.global_zero_confirm_assign_bonus
                        if prev_states[i] == STATE_LOITER:
                            score += scn.global_zero_confirm_loiter_bonus
                        elif prev_states[i] == STATE_SEARCH:
                            score += scn.global_zero_confirm_search_pull_bonus
                    if h == comp_hint:
                        score += 0.60
                    if h in visible_targets:
                        score += 0.50
                    if service["zero_confirm"] > 0.0:
                        score += 0.55
                    if service["is_min_confirm"] > 0.0:
                        score += 0.38
                    if confirm_reserved_target_for_uav[i] == h:
                        score += 0.85
                    if prev_target >= 0 and h == prev_target:
                        score += scn.target_switch_stickiness_bonus
                        if target_service_lock[i] == h and target_service_hold_timer[i] > 0:
                            score += scn.target_switch_stickiness_bonus
                            score += 0.12 * float(target_service_hold_timer[i])
                        if confirm_service_lock[i] == h and confirm_service_hold_timer[i] > 0:
                            score += scn.confirm_target_stickiness_bonus
                            score += 0.18 * float(confirm_service_hold_timer[i])
                        elif prev_states[i] == STATE_CONFIRM:
                            score += 0.75 * scn.confirm_target_stickiness_bonus
                        elif same_target_steps[i] < scn.min_target_service_steps:
                            score += 0.20 * float(scn.min_target_service_steps - same_target_steps[i])
                    elif target_service_lock[i] >= 0 and target_service_hold_timer[i] > 0 and h != target_service_lock[i]:
                        score -= 0.75 * scn.target_switch_stickiness_bonus
                    if forced_target >= 0 and h == forced_target:
                        score += 4.20
                    if score > best_score:
                        best_score = score
                        best_target = int(h)

                if forced_target >= 0:
                    assigned_target[i] = int(forced_target)
                else:
                    assigned_target[i] = best_target
                target_assign_loads[assigned_target[i]] += 1.0

            if assigned_target[i] < 0 and critical_zero_confirm_target_idx >= 0 and battery[i] > scn.zero_confirm_recovery_loiter_min_battery_factor * low_fraction_threshold:
                desired_critical = desired_load_for_target(
                    critical_zero_confirm_target_idx,
                    target_track_steps,
                    target_confirm_steps,
                    target_confirm_credit,
                    confirmed_now,
                    scn,
                )
                if target_assign_loads[critical_zero_confirm_target_idx] + 0.5 < desired_critical:
                    assigned_target[i] = int(critical_zero_confirm_target_idx)
                    target_assign_loads[assigned_target[i]] += 1.0

            engaged = assigned_target[i] >= 0
            is_comp_leader = (cid in comp_seed_leaders) and (int(comp_seed_leaders[cid]) == int(i))
            is_confirm_reserved = confirm_reserved_target_for_uav[i] >= 0 and (
                assigned_target[i] < 0 or assigned_target[i] == confirm_reserved_target_for_uav[i]
            )

            if is_comp_leader:
                role_factor = scn.role_return_factor_leader
            elif is_confirm_reserved:
                role_factor = scn.role_return_factor_confirm_reserved
            elif engaged:
                role_factor = scn.role_return_factor_track
            else:
                role_factor = scn.role_return_factor_search

            track_context_scale = 1.0
            proactive_context_scale = 1.0
            if engaged and assigned_target[i] >= 0 and (not is_comp_leader) and (not is_confirm_reserved):
                h_assigned = int(assigned_target[i])
                track_dist = float(dist_to_targets[i, h_assigned])
                role_relax, track_context_scale, proactive_context_scale, utility_priority = tracker_return_softness(
                    h_assigned,
                    track_dist,
                    bool(h_assigned in visible_targets),
                    target_track_steps,
                    target_confirm_steps,
                    target_confirm_credit,
                    confirmed_now,
                    scn,
                )
                role_factor -= role_relax
                if utility_priority > 0.45 and track_dist <= 1.18 * scn.detect_radius:
                    proactive_context_scale *= 0.92

            role_factor = max(role_factor * track_context_scale, scn.hard_return_floor if engaged else 0.0)
            hard_return_threshold = role_factor * scn.early_return_factor * reserve_needed
            hard_return_thresholds[i] = max(hard_return_threshold, low_fraction_threshold)
            proactive_factor_base = scn.proactive_resupply_factor_engaged if engaged else scn.proactive_resupply_factor_search
            proactive_threshold = role_factor * proactive_factor_base * proactive_context_scale * reserve_needed
            if engaged and assigned_target[i] >= 0 and not confirmed_now[assigned_target[i]]:
                proactive_threshold *= scn.proactive_return_softening_track

            should_return = battery[i] <= hard_return_thresholds[i]
            should_opportunistic = (
                (not should_return)
                and battery[i] <= proactive_threshold
                and dist_supply <= scn.proactive_supply_radius
                and len(visible_targets) == 0
            )

            if return_release_cooldown[i] > 0 and not should_return:
                should_opportunistic = False

            if should_return or should_opportunistic:
                states[i] = STATE_RETURN
                return_priority[i] = 2 if should_return else 1
                return_lock[i] = max(return_lock[i], scn.return_hysteresis_steps)
                if prev_states[i] != STATE_RETURN:
                    return_hold_timer[i] = scn.return_min_hold_steps
                continue

            if assigned_target[i] >= 0:
                chosen = int(assigned_target[i])
                states[i] = STATE_TRACK
            else:
                states[i] = STATE_SEARCH

        # Aynı component içinde toplu RETURN'i sınırla.
        # Hard-threshold altına düşenler bu kuralı bypass eder; sadece opportunistic dönenler sıraya alınır.
        for cid, comp in enumerate(components):
            comp = np.asarray(comp, dtype=int)
            comp_returners = [int(i) for i in comp if states[i] == STATE_RETURN]
            active_non_resupply = [int(i) for i in comp if states[i] != STATE_RESUPPLY]
            if len(comp_returners) <= scn.max_simultaneous_return_per_component:
                continue
            if len(comp_returners) >= len(active_non_resupply):
                continue

            hard_keep = [int(i) for i in comp_returners if return_priority[i] >= 2 or battery[i] <= hard_return_thresholds[i]]
            opportunistic = [int(i) for i in comp_returners if i not in hard_keep]

            # emergency escalation: tüm hard returner'lar dönebilir
            if len(hard_keep) > scn.max_simultaneous_return_per_component:
                keep_set = set(hard_keep)
            else:
                remaining_slots = max(scn.max_simultaneous_return_per_component - len(hard_keep), 0)
                keep_extra = sorted(
                    opportunistic,
                    key=lambda idx: (
                        battery[idx],
                        np.min(np.linalg.norm(scn.supply_points - uav_pos[idx], axis=1))
                    )
                )[:remaining_slots]
                keep_set = set(hard_keep + keep_extra)

            for idx in comp_returners:
                if idx in keep_set:
                    continue
                return_lock[idx] = 0
                return_priority[idx] = 0
                if loiter_release_cooldown[idx] <= 0:
                    states[idx] = STATE_LOITER
                    loiter_anchor[idx] = uav_pos[idx].copy()
                    if prev_states[idx] != STATE_LOITER:
                        loiter_hold_timer[idx] = scn.loiter_min_hold_steps
                else:
                    states[idx] = STATE_TRACK if assigned_target[idx] >= 0 else STATE_SEARCH

        # LOITER üst sınırı: fazla bekleyenleri zorla TRACK/SEARCH'e itmek yerine güvenli holding pattern'e al
        for cid, comp in enumerate(components):
            comp = np.asarray(comp, dtype=int)
            comp_loiterers = [int(i) for i in comp if states[i] == STATE_LOITER and assigned_target[i] >= 0]
            if len(comp_loiterers) > scn.max_loiter_per_component:
                keep = sorted(comp_loiterers, key=lambda idx: (battery[idx], np.min(np.linalg.norm(scn.supply_points - uav_pos[idx], axis=1))))[:scn.max_loiter_per_component]
                keep_set = set(keep)
                for slot_rank, idx in enumerate(comp_loiterers):
                    if idx in keep_set:
                        continue
                    assigned_target[idx] = -1
                    search_reinject_target[idx] = -1
                    loiter_anchor[idx] = holding_pattern_anchor(uav_pos[idx], scn.supply_points, scn, slot_id=cid * 11 + slot_rank)
                    loiter_step_counter[idx] = 0

        for h in range(scn.n_targets):
            loiterers = [
                int(i) for i in range(scn.n_uav)
                if states[i] == STATE_LOITER and assigned_target[i] == h
            ]
            if len(loiterers) > scn.max_loiter_per_target:
                keep = sorted(loiterers, key=lambda idx: (battery[idx], dist_to_targets[idx, h]))[:scn.max_loiter_per_target]
                keep_set = set(keep)
                for slot_rank, idx in enumerate(loiterers):
                    if idx in keep_set:
                        continue
                    assigned_target[idx] = -1
                    search_reinject_target[idx] = -1
                    loiter_anchor[idx] = holding_pattern_anchor(uav_pos[idx], scn.supply_points, scn, slot_id=h * 13 + slot_rank)
                    loiter_step_counter[idx] = 0

        loiter_low_floor = scn.low_battery_return_fraction * scn.battery_capacity
        for i in range(scn.n_uav):
            if states[i] == STATE_LOITER:
                loiter_step_counter[i] += 1
            else:
                loiter_step_counter[i] = 0

            if states[i] == STATE_LOITER and loiter_step_counter[i] > scn.max_loiter_steps:
                if critical_zero_confirm_target_idx >= 0 and battery[i] > scn.zero_confirm_recovery_loiter_min_battery_factor * loiter_low_floor:
                    assigned_target[i] = int(critical_zero_confirm_target_idx)
                    states[i] = STATE_TRACK
                    loiter_release_cooldown[i] = scn.loiter_release_cooldown_steps
                    loiter_step_counter[i] = 0
                elif assigned_target[i] >= 0 or battery[i] <= 1.25 * loiter_low_floor:
                    assigned_target[i] = -1
                    search_reinject_target[i] = -1
                    loiter_anchor[i] = holding_pattern_anchor(uav_pos[i], scn.supply_points, scn, slot_id=i + t)
                    loiter_step_counter[i] = 0
                else:
                    recovery_candidates = [
                        h for h in range(scn.n_targets)
                        if float(target_confirm_steps[h]) <= 0.0
                        and float(target_track_steps[h]) >= float(scn.zero_confirm_recovery_trigger_track_steps)
                    ]
                    if recovery_candidates and battery[i] > scn.zero_confirm_recovery_loiter_min_battery_factor * loiter_low_floor:
                        best_h = max(
                            recovery_candidates,
                            key=lambda hh: (
                                zero_confirm_recovery_score(
                                    hh,
                                    target_track_steps,
                                    target_confirm_steps,
                                    target_confirm_credit,
                                    confirmed_now,
                                    scn,
                                )
                                - 0.03 * float(dist_to_targets[i, hh])
                            ),
                        )
                        assigned_target[i] = int(best_h)
                        states[i] = STATE_TRACK
                        loiter_release_cooldown[i] = scn.loiter_release_cooldown_steps
                        loiter_step_counter[i] = 0
                    else:
                        states[i] = STATE_SEARCH
                        loiter_release_cooldown[i] = scn.loiter_release_cooldown_steps
                        loiter_step_counter[i] = 0

        # v69: küçük bir SEARCH rezervi tut. Kritik zero-confirm hedef yoksa ve hedef yükü yeterince doluysa,
        # en uzak / yüksek bataryalı bazı tracker'ları SEARCH'e geri açarak keşif kabiliyetini tamamen öldürme.
        if critical_zero_confirm_target_idx < 0:
            current_search_agents = int(np.sum(states == STATE_SEARCH))
            reserve_needed = max(scn.search_reserve_agents - current_search_agents, 0)
            if reserve_needed > 0:
                reserve_candidates = []
                for i in range(scn.n_uav):
                    if states[i] != STATE_TRACK or assigned_target[i] < 0:
                        continue
                    h = int(assigned_target[i])
                    if float(target_confirm_steps[h]) < float(scn.search_reserve_confirm_floor):
                        continue
                    if battery[i] < scn.search_reserve_min_battery_frac * scn.battery_capacity:
                        continue
                    track_dist = float(dist_to_targets[i, h])
                    if track_dist < scn.search_reserve_min_track_distance:
                        continue

                    desired_h = desired_load_for_target(
                        h,
                        target_track_steps,
                        target_confirm_steps,
                        target_confirm_credit,
                        confirmed_now,
                        scn,
                    )
                    overload = float(target_assign_loads[h]) - desired_h
                    if overload < -0.25:
                        continue

                    battery_score = battery[i] / max(float(scn.battery_capacity), 1.0)
                    score = 1.25 * overload + 0.05 * track_dist + 0.35 * battery_score
                    reserve_candidates.append((score, int(i)))

                reserve_candidates.sort(reverse=True)
                selected_reserve = set()
                for _, idx in reserve_candidates[:reserve_needed]:
                    selected_reserve.add(int(idx))

                for idx in selected_reserve:
                    prev_h = int(assigned_target[idx])
                    if prev_h >= 0:
                        target_assign_loads[prev_h] = max(target_assign_loads[prev_h] - 1.0, 0.0)
                    assigned_target[idx] = -1
                    search_reinject_target[idx] = prev_h
                    states[idx] = STATE_SEARCH
                    loiter_step_counter[idx] = 0
                    loiter_hold_timer[idx] = 0
                    return_lock[idx] = 0
                    return_priority[idx] = 0

        # CONFIRM için minimum ekip şartı + rezerv ekip + kredi tabanlı onay
        confirm_support_counts = np.zeros(scn.n_targets, dtype=int)
        confirm_reserved_team = {h: [] for h in range(scn.n_targets)}
        stale_release_targets = set()

        for h in range(scn.n_targets):
            confirm_support_counts[h] = int(np.sum(
                (assigned_target == h)
                & (states != STATE_RETURN)
                & (states != STATE_RESUPPLY)
                & (states != STATE_LOITER)
                & (dist_to_targets[:, h] <= scn.confirm_support_radius)
            ))

            if target_reservation_release_cooldown[h] > 0:
                confirm_reserved_team[h] = []
                confirm_reservation_stale_steps[h] = 0
                confirm_reservation_prev_mean_dist[h] = np.inf
                continue

            prev_reserved = [
                int(i) for i in range(scn.n_uav)
                if confirm_reserved_target_for_uav[i] == h
                and confirm_reservation_timer[i] > 0
                and states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)
                and assigned_target[i] == h
            ]

            candidates = [
                int(i) for i in range(scn.n_uav)
                if assigned_target[i] == h and states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)
            ]
            sorted_candidates = sorted(
                candidates,
                key=lambda idx: (
                    dist_to_targets[idx, h],
                    -battery[idx]
                )
            )

            team = []
            for idx in prev_reserved:
                if idx not in team:
                    team.append(idx)

            for idx in sorted_candidates:
                if idx not in team:
                    team.append(idx)
                if len(team) >= scn.confirm_required_uav:
                    break

            team = team[:scn.confirm_required_uav]
            if team:
                team_mean_dist = float(np.mean([dist_to_targets[idx, h] for idx in team]))
                prev_mean = float(confirm_reservation_prev_mean_dist[h])
                progress_ok = np.isfinite(prev_mean) and team_mean_dist < prev_mean - scn.reservation_progress_epsilon
                credit_progress_ok = float(target_confirm_credit[h]) > scn.reservation_credit_gain_epsilon
                recent_obs_ok = float(target_observation_memory[h]) >= 1.5

                if progress_ok or credit_progress_ok or recent_obs_ok:
                    confirm_reservation_stale_steps[h] = 0
                else:
                    confirm_reservation_stale_steps[h] += 1
                confirm_reservation_prev_mean_dist[h] = team_mean_dist

                if confirm_reservation_stale_steps[h] >= scn.reservation_stale_steps_limit:
                    stale_release_targets.add(h)
                    team = []
                    confirm_reservation_stale_steps[h] = 0
                    confirm_reservation_prev_mean_dist[h] = np.inf
                    target_reservation_release_cooldown[h] = scn.reservation_release_cooldown_steps
            else:
                confirm_reservation_stale_steps[h] = 0
                confirm_reservation_prev_mean_dist[h] = np.inf

            confirm_reserved_team[h] = team

        new_reserved_target = np.full(scn.n_uav, -1, dtype=int)
        new_reserved_timer = np.maximum(confirm_reservation_timer - 1, 0)

        for h in range(scn.n_targets):
            feasible = confirm_feasible(
                h, confirm_reserved_team[h], dist_to_targets, battery, states, scn
            ) if h not in stale_release_targets else False

            credit_value, support_count, near_count, best_dist, obs_memory, credit_gain = update_confirm_credit(
                h,
                confirm_reserved_team[h],
                dist_to_targets,
                int(detection_count[h, t]),
                target_confirm_credit,
                target_observation_memory,
                states,
                scn,
            )

            if h in stale_release_targets and credit_gain <= scn.reservation_credit_gain_epsilon:
                target_reservation_release_cooldown[h] = scn.reservation_release_cooldown_steps

            if h not in stale_release_targets:
                for idx in confirm_reserved_team[h]:
                    new_reserved_target[idx] = h
                    new_reserved_timer[idx] = scn.confirm_reservation_slack_steps

            commit_ready = (
                (h not in stale_release_targets)
                and (not feasible)
                and target_commit_cooldown[h] == 0
                and credit_value >= scn.confirm_commit_credit_ratio * scn.confirm_credit_required
                and support_count >= scn.confirm_commit_min_support
                and np.isfinite(best_dist)
                and best_dist <= scn.confirm_commit_support_radius
            )
            commit_team = []
            if commit_ready:
                commit_team = sorted(
                    [idx for idx in confirm_reserved_team[h] if states[idx] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)],
                    key=lambda idx: (dist_to_targets[idx, h], -battery[idx])
                )[:max(1, scn.confirm_commit_max_uav)]
                if commit_team:
                    credit_value = min(
                        float(scn.confirm_credit_required) + 1.5,
                        float(credit_value) + scn.confirm_commit_window_bonus * len(commit_team),
                    )
                    target_confirm_credit[h] = credit_value
                    target_commit_cooldown[h] = scn.confirm_commit_cooldown_steps
                    for idx in commit_team:
                        confirm_commit_hold_timer[idx] = scn.confirm_commit_hold_steps
                        confirm_commit_target_for_uav[idx] = h

            for i in range(scn.n_uav):
                if assigned_target[i] != h or states[i] in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER, STATE_SEARCH):
                    continue
                if feasible and i in confirm_reserved_team[h]:
                    states[i] = STATE_CONFIRM
                elif commit_ready and i in commit_team:
                    states[i] = STATE_CONFIRM
                else:
                    states[i] = STATE_TRACK

            confirmed_now[h] = credit_value >= scn.confirm_credit_required
            if confirmed_now[h]:
                target_confirmed_ever[h] = True

        confirm_reserved_target_for_uav = new_reserved_target
        confirm_reservation_timer = new_reserved_timer
        target_confirm_credit_log[t] = target_confirm_credit

        for i in range(scn.n_uav):
            if confirm_commit_hold_timer[i] > 0 and confirm_commit_target_for_uav[i] >= 0:
                h_commit = int(confirm_commit_target_for_uav[i])
                if states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER):
                    assigned_target[i] = h_commit
                    states[i] = STATE_CONFIRM
                else:
                    confirm_commit_hold_timer[i] = 0
                    confirm_commit_target_for_uav[i] = -1

        # Coverage için SEARCH yeniden-enjeksiyonu: hedef yükü ihtiyaçtan fazla ise fazlalığı secondary sweep'e aktar
        for h in range(scn.n_targets):
            desired_load_h = desired_load_for_target(
                h,
                target_track_steps,
                target_confirm_steps,
                target_confirm_credit,
                confirmed_now,
                scn,
            )
            overload = float(target_assign_loads[h]) - desired_load_h
            if overload < scn.search_reinject_overload_margin:
                continue
            if target_confirm_credit[h] < scn.search_reinject_credit_floor_ratio * scn.confirm_credit_required and target_confirm_steps[h] <= 0:
                continue

            reinject_candidates = []
            for i in range(scn.n_uav):
                if not (
                    states[i] == STATE_TRACK
                    and assigned_target[i] == h
                    and i != current_leader_idx
                    and i not in confirm_reserved_team[h]
                ):
                    continue
                gx = int(np.clip((uav_pos[i, 0] - scn.map_min) // scn.cover_grid_size, 0, scn.n_grid - 1))
                gy = int(np.clip((uav_pos[i, 1] - scn.map_min) // scn.cover_grid_size, 0, scn.n_grid - 1))
                recent_local = float(recent_coverage_heat[gx, gy])
                if same_target_steps[i] >= scn.search_reinject_same_target_steps or recent_local >= scn.search_reinject_recent_heat_threshold:
                    reinject_candidates.append(int(i))

            if not reinject_candidates:
                continue

            reinject_candidates = sorted(
                reinject_candidates,
                key=lambda idx: (
                    -same_target_steps[idx],
                    -float(recent_coverage_heat[
                        int(np.clip((uav_pos[idx, 0] - scn.map_min) // scn.cover_grid_size, 0, scn.n_grid - 1)),
                        int(np.clip((uav_pos[idx, 1] - scn.map_min) // scn.cover_grid_size, 0, scn.n_grid - 1)),
                    ]),
                    -dist_to_targets[idx, h],
                    battery[idx],
                )
            )

            reinject_n = max(1, min(scn.search_reinject_max_per_target, int(np.ceil(overload))))
            for idx in reinject_candidates[:reinject_n]:
                states[idx] = STATE_SEARCH
                search_reinject_target[idx] = h
                assigned_target[idx] = h

        # TRACK/CONFIRM -> SEARCH histerezisi: sınır bölgedeki mikro-kararsızlığı azalt
        for i in range(scn.n_uav):
            if prev_states[i] in (STATE_TRACK, STATE_CONFIRM) and states[i] == STATE_SEARCH and prev_assigned_target[i] >= 0:
                h_prev = int(prev_assigned_target[i])
                dist_keep = float(dist_to_targets[i, h_prev]) <= scn.track_search_hysteresis_dist_scale * scn.detect_radius
                mem_keep = int(local_memory_age[i, h_prev]) <= scn.track_search_hysteresis_memory_steps
                service_keep = target_service_hold_timer[i] > 0 or confirm_service_hold_timer[i] > 0
                if track_search_drop_hold_timer[i] > 0 and (dist_keep or mem_keep or service_keep):
                    states[i] = STATE_TRACK
                    assigned_target[i] = h_prev
                    target_assign_loads[h_prev] += 1.0

        # LOITER/RETURN histerezisi: ani gidip-gelmeleri azalt
        for i in range(scn.n_uav):
            if prev_states[i] == STATE_RETURN and states[i] != STATE_RETURN and return_hold_timer[i] > 0 and resupply_timer[i] <= 0:
                states[i] = STATE_RETURN
            if prev_states[i] == STATE_LOITER and states[i] not in (STATE_LOITER, STATE_RETURN, STATE_RESUPPLY) and loiter_hold_timer[i] > 0:
                states[i] = STATE_LOITER

        for i in range(scn.n_uav):
            if states[i] == STATE_RETURN:
                if prev_states[i] != STATE_RETURN:
                    return_hold_timer[i] = scn.return_min_hold_steps
                else:
                    return_hold_timer[i] = max(return_hold_timer[i] - 1, 0)
            else:
                if prev_states[i] == STATE_RETURN:
                    return_release_cooldown[i] = scn.return_release_cooldown_steps
                return_hold_timer[i] = max(return_hold_timer[i] - 1, 0)

            if states[i] == STATE_LOITER:
                if prev_states[i] != STATE_LOITER:
                    loiter_hold_timer[i] = scn.loiter_min_hold_steps
                else:
                    loiter_hold_timer[i] = max(loiter_hold_timer[i] - 1, 0)
            else:
                if prev_states[i] == STATE_LOITER:
                    loiter_release_cooldown[i] = scn.loiter_release_cooldown_steps
                loiter_hold_timer[i] = max(loiter_hold_timer[i] - 1, 0)

        visibility_radius = scn.detect_radius * scn.visibility_radius_scale
        for h in range(scn.n_targets):
            visible_team = int(np.sum(((states == STATE_TRACK) | (states == STATE_CONFIRM)) & (assigned_target == h) & (dist_to_targets[:, h] <= visibility_radius)))
            if visible_team >= scn.visibility_min_team:
                target_visible_streak[h] += 1
                target_max_visible_streak[h] = max(target_max_visible_streak[h], target_visible_streak[h])
            else:
                if target_visible_streak[h] > 0:
                    target_visibility_breaks[h] += 1
                target_visible_streak[h] = 0

        # per-target TRACK / CONFIRM adım logları
        for h in range(scn.n_targets):
            if np.any((states == STATE_TRACK) & (assigned_target == h)):
                target_track_steps[h] += 1
            if np.any((states == STATE_CONFIRM) & (assigned_target == h)):
                target_confirm_steps[h] += 1
            if target_confirm_credit[h] >= scn.confirm_credit_required:
                target_confirmed_ever[h] = True
            if target_confirmed_ever[h] and target_completion_step[h] < 0:
                target_completion_step[h] = t

        target_completed_history[t] = target_confirmed_ever.copy()

        state_switch_penalty += 0.03 * np.sum(states != prev_states)
        old_prev_states = prev_states.copy()
        old_prev_assigned_target = prev_assigned_target.copy()
        prev_states = states.copy()

        new_same_target_steps = np.zeros(scn.n_uav, dtype=int)
        for i in range(scn.n_uav):
            if states[i] in (STATE_TRACK, STATE_CONFIRM) and assigned_target[i] >= 0:
                if old_prev_assigned_target[i] == assigned_target[i]:
                    new_same_target_steps[i] = same_target_steps[i] + 1
                else:
                    new_same_target_steps[i] = 1
        same_target_steps = new_same_target_steps
        prev_assigned_target = assigned_target.copy()

        for i in range(scn.n_uav):
            current_target = int(assigned_target[i])
            engaged_now = states[i] in (STATE_TRACK, STATE_CONFIRM) and current_target >= 0
            prev_engaged_same = (
                old_prev_states[i] in (STATE_TRACK, STATE_CONFIRM)
                and old_prev_assigned_target[i] == current_target
            )

            if engaged_now:
                if not prev_engaged_same:
                    target_service_hold_timer[i] = max(scn.min_target_service_steps - 1, 0)
                    target_service_lock[i] = current_target
                elif target_service_lock[i] == current_target:
                    target_service_hold_timer[i] = max(target_service_hold_timer[i] - 1, 0)
                else:
                    target_service_hold_timer[i] = max(scn.min_target_service_steps - 1, 0)
                    target_service_lock[i] = current_target
            else:
                target_service_hold_timer[i] = 0
                target_service_lock[i] = -1

            if old_prev_states[i] in (STATE_TRACK, STATE_CONFIRM) and states[i] == STATE_SEARCH:
                track_search_drop_hold_timer[i] = scn.track_search_hysteresis_steps
            elif states[i] in (STATE_TRACK, STATE_CONFIRM):
                track_search_drop_hold_timer[i] = scn.track_search_hysteresis_steps
            else:
                track_search_drop_hold_timer[i] = max(track_search_drop_hold_timer[i] - 1, 0)

            if engaged_now and states[i] == STATE_CONFIRM:
                if not (old_prev_states[i] == STATE_CONFIRM and old_prev_assigned_target[i] == current_target):
                    confirm_service_hold_timer[i] = max(scn.min_confirm_service_steps - 1, 0)
                    confirm_service_lock[i] = current_target
                elif confirm_service_lock[i] == current_target:
                    confirm_service_hold_timer[i] = max(confirm_service_hold_timer[i] - 1, 0)
                else:
                    confirm_service_hold_timer[i] = max(scn.min_confirm_service_steps - 1, 0)
                    confirm_service_lock[i] = current_target
            elif engaged_now and confirm_service_lock[i] == current_target and confirm_service_hold_timer[i] > 0:
                confirm_service_hold_timer[i] = max(confirm_service_hold_timer[i] - 1, 0)
            else:
                confirm_service_hold_timer[i] = 0
                if states[i] != STATE_CONFIRM:
                    confirm_service_lock[i] = -1

            if confirm_commit_hold_timer[i] > 0:
                if states[i] == STATE_CONFIRM and assigned_target[i] == confirm_commit_target_for_uav[i]:
                    confirm_commit_hold_timer[i] = max(confirm_commit_hold_timer[i] - 1, 0)
                else:
                    confirm_commit_hold_timer[i] = 0
                    confirm_commit_target_for_uav[i] = -1
            elif confirm_commit_target_for_uav[i] >= 0 and states[i] != STATE_CONFIRM:
                confirm_commit_target_for_uav[i] = -1

            if states[i] == STATE_CONFIRM and assigned_target[i] >= 0:
                h_soft = int(assigned_target[i])
                using_soft_band = soft_confirm_band_allowed(
                    i, h_soft, uav_pos, target_pos, battery, states, assigned_target, soft_confirm_band_timer, scn
                ) and float(dist_to_targets[i, h_soft]) < desired_tracking_standoff_radius(scn)
                if using_soft_band:
                    soft_confirm_band_timer[i] += 1
                else:
                    soft_confirm_band_timer[i] = 0
            else:
                soft_confirm_band_timer[i] = 0

        state_traj[t] = states
        assigned_target_traj[t] = assigned_target

        search_waypoints, search_waypoint_age, search_waypoint_vel, search_pbest, search_pbest_score = build_search_waypoints(
            states,
            components,
            uav_pos,
            coverage_heat,
            recent_coverage_heat,
            search_waypoints,
            search_waypoint_age,
            search_waypoint_vel,
            search_pbest,
            search_pbest_score,
            scn,
            rng,
        )

        # Karşılaştırmalı lider seçimi
        leader_idx, leader_hold_steps = choose_leader_index(
            battery,
            states,
            uav_pos,
            target_pos,
            assigned_target,
            local_memory_pos,
            local_memory_age,
            scn,
            prev_leader_idx=current_leader_idx,
            leader_hold_steps=leader_hold_steps,
            leader_usage_counts=leader_usage_counts,
        )
        current_leader_idx = int(leader_idx)
        leader_idx_traj[t] = leader_idx
        leader_usage_counts[leader_idx] += 1

        # Lider-hedef mesafe logu
        if assigned_target[leader_idx] >= 0:
            leader_target_distance_log[t] = float(dist_to_targets[leader_idx, assigned_target[leader_idx]])
        else:
            leader_target_distance_log[t] = float(np.min(dist_to_targets[leader_idx]))

        # tracker ortalama hedef mesafesi
        tracker_dists = []
        for i in range(scn.n_uav):
            if states[i] in (STATE_TRACK, STATE_CONFIRM) and assigned_target[i] >= 0:
                tracker_dists.append(dist_to_targets[i, assigned_target[i]])
        if len(tracker_dists) > 0:
            avg_tracker_target_distance_log[t] = float(np.mean(tracker_dists))

        leader_forward = normalize(uav_vel[leader_idx]) if np.linalg.norm(uav_vel[leader_idx]) > 1e-6 else np.array([1.0, 0.0])

        if states[leader_idx] == STATE_RETURN:
            leader_task_dir, _ = return_force(uav_pos[leader_idx], scn.supply_points)
            leader_forward = blend_vectors(leader_forward, leader_task_dir, 0.6)
        elif states[leader_idx] in (STATE_TRACK, STATE_CONFIRM) and assigned_target[leader_idx] >= 0:
            h_lead = assigned_target[leader_idx]
            lead_mem = local_memory_pos[leader_idx, h_lead]
            leader_task_dir = normalize(lead_mem - uav_pos[leader_idx])
            leader_forward = blend_vectors(leader_forward, leader_task_dir, 0.6)
        elif states[leader_idx] == STATE_SEARCH:
            leader_task_dir = coverage_force(uav_pos[leader_idx], coverage_heat, scn)
            leader_search_dir = search_guidance_force(
                uav_pos[leader_idx],
                local_memory_pos[leader_idx],
                local_memory_age[leader_idx],
                scn,
            )
            leader_wp_dir = normalize(search_waypoints[leader_idx] - uav_pos[leader_idx])
            leader_search_dir = blend_vectors(leader_search_dir, leader_wp_dir, 0.78)
            leader_task_dir = blend_vectors(leader_task_dir, leader_search_dir, scn.search_guidance_blend)
            leader_forward = blend_vectors(leader_forward, leader_task_dir, 0.6)

        formation_targets = {}
        component_leaders = {}
        component_leader_by_cid = {}
        if scn.formation_enabled:
            active, leader_scores = leader_candidate_scores(
                battery,
                states,
                uav_pos,
                target_pos,
                assigned_target,
                local_memory_pos,
                local_memory_age,
                scn,
            )
            score_map = dict(leader_scores)
            for cid, comp in enumerate(components):
                comp_active = [int(i) for i in comp if states[i] not in (STATE_RETURN, STATE_RESUPPLY, STATE_LOITER)]
                if not comp_active:
                    continue
                comp_leader = min(comp_active, key=lambda idx: score_map.get(int(idx), 1e9))
                component_leaders[int(comp_leader)] = np.array(comp, dtype=int)
                component_leader_by_cid[int(cid)] = int(comp_leader)

            for comp_leader, comp_members in component_leaders.items():
                comp_forward = normalize(uav_vel[comp_leader])
                if np.linalg.norm(comp_forward) < 1e-12:
                    comp_forward = leader_forward if comp_leader == leader_idx else np.array([1.0, 0.0], dtype=float)

                for phase_state in (STATE_SEARCH, STATE_TRACK):
                    phase_ids = [int(i) for i in comp_members if i != comp_leader and states[i] == phase_state]
                    if not phase_ids:
                        continue
                    phase_mode = phase_specific_formation_mode(phase_state, scn)
                    if phase_mode is None:
                        continue
                    if phase_state == STATE_TRACK:
                        spacing_long = scn.formation_spacing_long * 1.20
                        spacing_lat = scn.formation_spacing_lat * 1.10
                        arc_radius = scn.formation_arc_radius * 1.10
                    else:
                        spacing_long = scn.formation_spacing_long
                        spacing_lat = scn.formation_spacing_lat
                        arc_radius = scn.formation_arc_radius

                    body_offsets = build_formation_offsets(
                        len(phase_ids),
                        phase_mode,
                        spacing_long,
                        spacing_lat,
                        arc_radius,
                        scn.formation_arc_angle_deg,
                    )
                    target_points = np.array(
                        [world_from_leader_frame(uav_pos[comp_leader], comp_forward, offset) for offset in body_offsets],
                        dtype=float,
                    )
                    formation_targets.update(assign_slots_hungarian(phase_ids, target_points, uav_pos))

        new_vel = uav_vel.copy()

        for i in range(scn.n_uav):
            if states[i] == STATE_RESUPPLY:
                new_vel[i] = np.zeros(2)
                continue

            diffs = uav_pos - uav_pos[i]
            dists = np.linalg.norm(diffs, axis=1)
            neighbor_mask = (dists > 1e-9) & (dists < scn.neighbor_radius)
            neighbors = np.where(neighbor_mask)[0]

            f_sep = np.zeros(2)
            f_align = np.zeros(2)
            f_coh = np.zeros(2)

            if len(neighbors) > 0:
                for j in neighbors:
                    away = uav_pos[i] - uav_pos[j]
                    dj = np.linalg.norm(away)
                    if dj < scn.safe_distance * 2.2:
                        f_sep += away / max(dj ** 2, 1e-6) * 2.5

                f_align = normalize(np.mean(uav_vel[neighbors], axis=0) - uav_vel[i])
                f_coh = normalize(np.mean(uav_pos[neighbors], axis=0) - uav_pos[i])
            else:
                isolation_penalty += 0.01

            guide_hint = normalize(uav_vel[i]) if np.linalg.norm(uav_vel[i]) > 1e-12 else None
            f_obst = obstacle_force(uav_pos[i], scn, guide_dir=guide_hint)
            obst_mag = np.linalg.norm(f_obst)
            f_cover = coverage_force(
                uav_pos[i],
                coverage_heat,
                scn,
                recent_heat=recent_coverage_heat,
                recent_weight=scn.coverage_recent_weight,
            )

            f_target = np.zeros(2)
            f_orbit = np.zeros(2)
            f_form = np.zeros(2)
            f_search = np.zeros(2)
            exploration_force = np.zeros(2)
            f_pair = pairwise_barrier_force(uav_pos[i], uav_pos, scn.safe_distance, i)
            f_tbar = target_barrier_force(uav_pos[i], target_pos, effective_standoff_radius(scn))
            cid = int(agent_component_id[i]) if i < len(agent_component_id) else -1
            f_rejoin = component_rejoin_force(
                uav_pos[i], cid, component_sizes, component_leader_by_cid, uav_pos, scn
            )
            mission_bias = np.zeros(2)
            noise = np.zeros(2)

            is_follower = (i != leader_idx) and (i in formation_targets)
            relax_scale = 1.0
            formation_disabled_by_obstacle = False

            if is_follower:
                f_form = normalize(formation_targets[i] - uav_pos[i])

                if obst_mag >= scn.formation_relax_high_threshold:
                    relax_scale = scn.formation_relax_min_scale
                    formation_disabled_by_obstacle = True
                    f_form = np.zeros(2)
                elif obst_mag >= scn.formation_relax_medium_threshold:
                    relax_scale = scn.formation_relax_medium_scale
                    f_form *= relax_scale
                    if obst_mag >= 0.85 * scn.formation_relax_high_threshold:
                        formation_disabled_by_obstacle = True
                        f_form = np.zeros(2)

            if states[i] == STATE_RETURN:
                f_ret, _ = return_force(uav_pos[i], scn.supply_points)
                f_target = f_ret
                mission_bias = blend_vectors(f_ret, f_rejoin, 0.20)
                noise = np.zeros(2)

            elif states[i] == STATE_LOITER:
                f_ret, _ = return_force(uav_pos[i], scn.supply_points)
                f_target = 0.20 * f_ret
                mission_bias = loiter_force(uav_pos[i], loiter_anchor[i], scn.supply_points, scn.loiter_supply_blend)
                noise = np.zeros(2)
                f_form = np.zeros(2)
                f_cover = np.zeros(2)

            elif states[i] == STATE_TRACK:
                noise = np.zeros(2)
                f_cover *= scn.track_cover_scale

                if assigned_target[i] >= 0:
                    h = assigned_target[i]
                    mem_pos = local_memory_pos[i, h]
                    mem_vel = target_vel[h]
                    desired_range = max(effective_standoff_radius(scn) + 1.0, 0.95 * scn.detect_radius)
                    f_target = target_vector(uav_pos[i], mem_pos, mem_vel, desired_range=desired_range)
                    track_dist_local = float(dist_to_targets[i, h])
                    service = target_service_state(
                        h,
                        target_track_steps,
                        target_confirm_steps,
                        target_confirm_credit,
                        confirmed_now,
                        scn,
                    )
                    if track_dist_local < 2.0 * scn.detect_radius:
                        pull_gain = scn.near_target_pull_gain
                    elif track_dist_local < 3.0 * scn.detect_radius:
                        pull_gain = scn.mid_target_pull_gain
                    else:
                        pull_gain = 1.0
                    pull_gain *= (
                        1.0
                        + scn.low_confirm_pull_gain * service["low_confirm_need"]
                        + scn.zero_confirm_pull_gain * service["zero_confirm"]
                    )
                    f_target *= pull_gain
                    track_min_range = desired_tracking_standoff_radius(scn)
                    f_target += standoff_force(
                        uav_pos[i], mem_pos, track_min_range,
                        gain=6.6,
                        soft_band=scn.standoff_soft_band,
                        target_vel=mem_vel,
                        tangent_gain=scn.standoff_tangent_gain,
                        gain_cap=scn.standoff_gain_cap,
                    )
                    mission_bias = normalize(mem_pos - uav_pos[i])
                    if cid in comp_target_point:
                        mission_bias = blend_vectors(
                            mission_bias, normalize(comp_target_point[cid] - uav_pos[i]), min(0.92, scn.subleader_memory_bias + 0.08)
                        )
                    mission_bias = blend_vectors(mission_bias, f_rejoin, 0.12)

                    if is_follower and not formation_disabled_by_obstacle:
                        f_target *= 0.35
                        mission_bias = blend_vectors(mission_bias, f_form, scn.formation_track_blend * relax_scale)

            elif states[i] == STATE_CONFIRM:
                noise = np.zeros(2)
                f_cover *= scn.confirm_cover_scale
                f_form = np.zeros(2)

                if assigned_target[i] >= 0:
                    h = assigned_target[i]
                    mem_pos = local_memory_pos[i, h]
                    mem_vel = target_vel[h]
                    desired_range = max(effective_standoff_radius(scn) + 0.8, 0.88 * scn.confirm_radius)
                    f_target = target_vector(uav_pos[i], mem_pos, mem_vel, desired_range=desired_range)
                    confirm_dist_local = float(dist_to_targets[i, h])
                    service = target_service_state(
                        h,
                        target_track_steps,
                        target_confirm_steps,
                        target_confirm_credit,
                        confirmed_now,
                        scn,
                    )
                    if confirm_dist_local < 2.0 * scn.confirm_radius:
                        pull_gain = scn.near_target_pull_gain
                    elif confirm_dist_local < 3.0 * scn.confirm_radius:
                        pull_gain = scn.mid_target_pull_gain
                    else:
                        pull_gain = 1.0
                    pull_gain *= (
                        1.0
                        + scn.low_confirm_pull_gain * service["low_confirm_need"]
                        + scn.zero_confirm_pull_gain * service["zero_confirm"]
                    )
                    f_target *= pull_gain
                    confirm_min_range = target_exclusion_radius_for_uav(
                        i, h, uav_pos, target_pos, battery, states, assigned_target, soft_confirm_band_timer, scn
                    )
                    f_target += standoff_force(
                        uav_pos[i], mem_pos, confirm_min_range,
                        gain=7.4,
                        soft_band=scn.standoff_soft_band,
                        target_vel=mem_vel,
                        tangent_gain=scn.standoff_tangent_gain,
                        gain_cap=scn.standoff_gain_cap,
                    )
                    f_orbit = orbit_vector_field(uav_pos[i], mem_pos, desired_range, clockwise=bool(h % 2))
                    mission_bias = blend_vectors(normalize(mem_pos - uav_pos[i]), f_orbit, 0.78)
                    if cid in comp_target_point:
                        mission_bias = blend_vectors(
                            mission_bias, normalize(comp_target_point[cid] - uav_pos[i]), 0.25
                        )

            else:
                f_search = search_guidance_force(
                    uav_pos[i],
                    local_memory_pos[i],
                    local_memory_age[i],
                    scn,
                )
                wp_dir = normalize(search_waypoints[i] - uav_pos[i])
                f_search = blend_vectors(f_search, wp_dir, 0.82)
                exploration_force = wp_dir
                if assigned_target[i] >= 0 and search_reinject_target[i] == assigned_target[i]:
                    h = assigned_target[i]
                    mem_pos = local_memory_pos[i, h]
                    sweep_dir = secondary_search_force(uav_pos[i], mem_pos, target_vel[h], t + 11 * i + 7 * h, scn)
                    gx = int(np.clip((uav_pos[i, 0] - scn.map_min) // scn.cover_grid_size, 0, scn.n_grid - 1))
                    gy = int(np.clip((uav_pos[i, 1] - scn.map_min) // scn.cover_grid_size, 0, scn.n_grid - 1))
                    recent_local = float(recent_coverage_heat[gx, gy])
                    sweep_blend = min(0.88, scn.search_secondary_sweep_blend + 0.04 * recent_local)
                    f_search = blend_vectors(f_search, sweep_dir, sweep_blend)
                if cid in comp_target_point:
                    comp_dir = normalize(comp_target_point[cid] - uav_pos[i])
                    f_search = blend_vectors(f_search, comp_dir, scn.subleader_memory_bias)
                mission_bias = blend_vectors(f_cover, f_search, scn.search_guidance_blend)
                mission_bias = blend_vectors(mission_bias, f_rejoin, scn.component_rejoin_strength)
                noise = normalize(rng.normal(0.0, 1.0, size=2)) * scn.search_noise
                if is_follower and not formation_disabled_by_obstacle:
                    mission_bias = blend_vectors(mission_bias, f_form, scn.formation_search_blend * relax_scale)

            scales = state_force_scales(states[i])
            acc = (
                scales["sep"] * w_sep * f_sep
                + scales["align"] * w_align * f_align
                + scales["coh"] * w_coh * f_coh
                + scales["target"] * w_target * f_target
                + scales["obst"] * w_obst * f_obst
                + scales["cover"] * w_cover * f_cover
                + scales["mission"] * w_mission * mission_bias
                + scales["noise"] * w_noise * noise
                + scales["return"] * w_return * (f_target if states[i] == STATE_RETURN else np.zeros(2))
                + scales["orbit"] * w_orbit * f_orbit
                + scales["form"] * w_form * f_form
                + scn.search_guidance_gain * f_search
                + scn.exploration_force_gain * exploration_force
                + 2.2 * f_rejoin
                + 2.8 * f_tbar
                + scales["pair"] * 2.2 * f_pair
            )

            acc = limit_norm(acc, scn.uav_max_acc)
            if states[i] == STATE_LOITER:
                new_vel[i] = limit_norm(scn.loiter_drag * uav_vel[i] + acc * scn.dt, scn.loiter_max_speed)
            else:
                new_vel[i] = limit_norm(uav_vel[i] + acc * scn.dt, scn.uav_max_speed)

        proposed_pos = np.clip(uav_pos + new_vel * scn.dt, scn.map_min, scn.map_max)
        safe_pos = apply_hard_safety_projection(proposed_pos, uav_pos, target_pos, scn, assigned_target, states, battery, soft_confirm_band_timer)
        safe_pos = enforce_absolute_hard_target_band(safe_pos, uav_pos, target_pos, scn, states)
        actual_delta = safe_pos - uav_pos
        step_move = np.linalg.norm(actual_delta, axis=1)
        total_distance += float(np.sum(step_move))

        prev_vel = uav_vel.copy()
        uav_pos = safe_pos
        uav_vel = np.where(step_move[:, None] > 1e-9, actual_delta / max(scn.dt, 1e-9), np.zeros_like(new_vel))

        energy_scale = np.ones(scn.n_uav, dtype=float) * scn.energy_state_search_scale
        energy_scale[states == STATE_TRACK] = scn.energy_state_track_scale
        energy_scale[states == STATE_CONFIRM] = scn.energy_state_confirm_scale
        energy_scale[states == STATE_RETURN] = scn.energy_state_return_scale
        energy_scale[states == STATE_RESUPPLY] = scn.energy_state_resupply_scale
        energy_scale[states == STATE_LOITER] = scn.energy_state_loiter_scale
        maneuver_scale = 1.0 + 0.25 * np.linalg.norm(uav_vel - prev_vel, axis=1)
        battery -= scn.battery_consumption_per_step * step_move * energy_scale * maneuver_scale
        battery = np.maximum(battery, 0.0)

        for i in range(scn.n_uav):
            if states[i] == STATE_RETURN:
                supply_idx = nearest_point_idx(uav_pos[i], scn.supply_points)
                if np.linalg.norm(uav_pos[i] - scn.supply_points[supply_idx]) <= scn.resupply_radius:
                    resupply_timer[i] = scn.resupply_wait_steps
                    uav_vel[i] = np.zeros(2)
            elif states[i] == STATE_RESUPPLY:
                resupply_timer[i] -= 1
                if resupply_timer[i] <= 0:
                    battery[i] = scn.battery_capacity
                    active_idx = np.where((states != STATE_RETURN) & (states != STATE_RESUPPLY) & (states != STATE_LOITER))[0]
                    if len(active_idx) > 0:
                        d_active = np.linalg.norm(uav_pos[active_idx] - uav_pos[i][None, :], axis=1)
                        j = int(active_idx[np.argmin(d_active)])
                        if np.min(d_active) <= scn.post_resupply_join_radius:
                            local_memory_pos[i] = local_memory_pos[j].copy()
                            local_memory_age[i] = local_memory_age[j].copy()
                            assigned_target_traj[max(t - 1, 0), i] = assigned_target_traj[max(t - 1, 0), j]

        dead_battery_now = (battery <= 1e-9) & (resupply_timer == 0)
        dead_entries = (~dead_battery_prev) & dead_battery_now
        battery_penalty += 20.0 * np.sum(dead_entries)
        dead_battery_prev = dead_battery_now

        pair_dist = np.linalg.norm(uav_pos[:, None, :] - uav_pos[None, :, :], axis=2)
        iu = np.triu_indices(scn.n_uav, 1)
        pair_vals = pair_dist[iu]
        collision_penalty += 2.0 * np.sum(np.maximum(scn.safe_distance - pair_vals, 0.0))

        for p in uav_pos:
            for center, radius in zip(scn.obstacle_centers, scn.obstacle_radii):
                dist = np.linalg.norm(p - center)
                if dist < radius + scn.obstacle_margin:
                    obstacle_penalty += 3.0 * (radius + scn.obstacle_margin - dist)

        target_pos, target_vel = update_targets(target_pos, target_vel, scn)
        post_target_safe_pos = apply_hard_safety_projection(
            uav_pos, uav_pos, target_pos, scn, assigned_target, states, battery, soft_confirm_band_timer
        )
        post_target_safe_pos = enforce_absolute_hard_target_band(post_target_safe_pos, uav_pos, target_pos, scn, states)
        post_target_shift = post_target_safe_pos - uav_pos
        post_target_move = np.linalg.norm(post_target_shift, axis=1)
        if np.any(post_target_move > 1e-9):
            uav_pos = post_target_safe_pos
            uav_vel = np.where(
                post_target_move[:, None] > 1e-9,
                post_target_shift / max(scn.dt, 1e-9),
                uav_vel,
            )


    tracked_targets = int(np.sum(target_confirmed_ever))
    confirmed_observations = int(np.sum(detection_count >= 2))
    coverage_cells = int(np.sum(coverage_heat > 0))
    coverage_total_cells = int(scn.n_grid * scn.n_grid)
    coverage_ratio = float(coverage_cells / max(coverage_total_cells, 1))

    low_threshold = scn.battery_capacity * scn.battery_low_threshold
    low_battery_events = count_low_battery_entries(battery_traj, low_threshold)

    continuity_scores = []
    for h in range(scn.n_targets):
        continuity_scores.append(
            longest_consecutive_true(detection_count[h] >= 2) / max(scn.total_steps, 1)
        )
    mean_tracking_continuity = float(np.mean(continuity_scores)) if continuity_scores else 0.0

    visibility_quality = float(np.sum(np.mean(np.clip(detection_count / 2.0, 0.0, 1.0), axis=1)))
    proximity_quality = float(np.sum(1.0 / (1.0 + target_min_distance)))
    smooth_distance_quality = float(np.sum(np.mean(1.0 / (1.0 + dist_to_targets), axis=0)))
    continuity_quality = float(np.sum(continuity_scores))
    visibility_continuity_bonus = scn.visibility_bonus_weight * float(np.mean(target_max_visible_streak / max(scn.total_steps, 1)))
    visibility_drop_penalty = scn.visibility_drop_penalty_weight * float(np.sum(target_visibility_breaks))
    mission_quality = (
        scn.proximity_quality_weight * proximity_quality
        + scn.smooth_distance_quality_weight * smooth_distance_quality
        + scn.continuity_quality_weight * continuity_quality
        + visibility_continuity_bonus
    )

    coverage_floor = scn.task_floor_coverage_ratio * max(float(scn.n_grid * scn.n_grid), 1.0)
    coverage_floor_penalty = scn.task_floor_penalty_coverage_gain * max(coverage_floor - float(coverage_cells), 0.0)
    confirm_floor_penalty = scn.task_floor_penalty_confirm_gain * max(scn.task_floor_confirmed_observations - float(confirmed_observations), 0.0)
    continuity_floor_penalty = scn.task_floor_penalty_continuity_gain * max(scn.task_floor_tracking_continuity - float(mean_tracking_continuity), 0.0)
    visibility_floor_penalty = scn.task_floor_penalty_visibility_gain * max(scn.task_floor_visibility_quality - float(visibility_quality), 0.0)
    task_floor_penalty = coverage_floor_penalty + confirm_floor_penalty + continuity_floor_penalty + visibility_floor_penalty

    loiter_steps = int(np.sum(state_traj == STATE_LOITER))
    loiter_penalty = scn.loiter_penalty_gain * max(loiter_steps - scn.loiter_penalty_free_steps, 0)

    flat_positions = uav_traj.reshape(-1, 2)
    supply_penalty = 0.0
    for sp in scn.supply_points:
        supply_penalty += np.min(np.linalg.norm(flat_positions - sp, axis=1))

    total_penalty = (
        collision_penalty
        + obstacle_penalty
        + isolation_penalty
        + battery_penalty
        + state_switch_penalty
        + fragmentation_penalty
        + visibility_drop_penalty
        + standoff_penalty
        + hard_standoff_penalty
        + task_floor_penalty
        + loiter_penalty
    )

    objectives = np.array([
        total_distance,
        -coverage_cells,
        -visibility_quality,
        -mission_quality,
        supply_penalty,
        low_battery_events,
    ], dtype=float)

    info = {
        "uav_traj": uav_traj,
        "target_traj": target_traj,
        "state_traj": state_traj,
        "battery_traj": battery_traj,
        "coverage_heat": coverage_heat,
        "coverage_cells": coverage_cells,
        "coverage_total_cells": coverage_total_cells,
        "coverage_ratio": coverage_ratio,
        "confirmed_observations": confirmed_observations,
        "tracked_targets": tracked_targets,
        "total_distance": total_distance,
        "supply_penalty": supply_penalty,
        "low_battery_events": low_battery_events,
        "penalty": total_penalty,
        "detection_count": detection_count,
        "target_confirmed_ever": target_confirmed_ever,
        "target_completed_history": target_completed_history,
        "target_completion_step": target_completion_step,
        "assigned_target_traj": assigned_target_traj,
        "component_count_traj": component_count_traj,
        "mean_tracking_continuity": mean_tracking_continuity,
        "visibility_quality": visibility_quality,
        "mission_quality": mission_quality,
        "smooth_distance_quality": smooth_distance_quality,
        "leader_idx_traj": leader_idx_traj,
        "penalty_collision": collision_penalty,
        "penalty_obstacle": obstacle_penalty,
        "penalty_isolation": isolation_penalty,
        "penalty_battery": battery_penalty,
        "penalty_state_switch": state_switch_penalty,
        "penalty_fragmentation": fragmentation_penalty,
        "penalty_visibility_drop": visibility_drop_penalty,
        "penalty_standoff": standoff_penalty,
        "penalty_hard_standoff": hard_standoff_penalty,
        "hard_standoff_breach_count": hard_standoff_breach_count,
        "hard_min_target_distance": hard_min_target_distance,
        "penalty_task_floor": task_floor_penalty,
        "penalty_loiter": loiter_penalty,
        "loiter_steps": loiter_steps,
        "penalty_floor_coverage": coverage_floor_penalty,
        "penalty_floor_confirmed": confirm_floor_penalty,
        "penalty_floor_continuity": continuity_floor_penalty,
        "penalty_floor_visibility": visibility_floor_penalty,
        "visibility_continuity_bonus": visibility_continuity_bonus,
        "target_max_visible_streak": target_max_visible_streak,
        "target_visibility_breaks": target_visibility_breaks,
        "leader_target_distance_log": leader_target_distance_log,
        "avg_tracker_target_distance_log": avg_tracker_target_distance_log,
        "min_uav_target_distance_log": min_uav_target_distance_log,
        "target_track_steps": target_track_steps,
        "target_confirm_steps": target_confirm_steps,
        "target_min_distance": target_min_distance,
    }

    return objectives, total_penalty, info


class WeightMOPSO:
    def __init__(self, scenario: Scenario, n_particles=20, n_iterations=28, archive_size=22):
        self.scn = scenario
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.archive_size = archive_size

        self.bounds = np.array([
            [0.5, 4.0],   # sep
            [0.0, 3.0],   # align
            [0.0, 3.0],   # coh
            [0.5, 4.0],   # target
            [1.0, 5.0],   # obst
            [0.0, 3.0],   # cover
            [0.0, 3.0],   # mission
            [0.0, 0.6],   # noise
            [0.5, 4.0],   # return
            [0.0, 3.0],   # orbit
            [0.0, 4.0],   # formation
        ], dtype=float)

        self.n_var = self.bounds.shape[0]
        self.n_obj = 6

        self.positions = None
        self.velocities = None
        self.pbest_positions = None
        self.pbest_fits = None
        self.archive = []

    def dominates(self, fit_a, fit_b, eps_pen=10.0, eps_obj=1e-9):
        obj_a, pen_a = fit_a
        obj_b, pen_b = fit_b

        if pen_a < pen_b - eps_pen:
            return True
        if pen_a > pen_b + eps_pen:
            return False

        return np.all(obj_a <= obj_b + eps_obj) and np.any(obj_a < obj_b - eps_obj)

    def crowding_distance(self, score_matrix):
        n = len(score_matrix)
        if n <= 2:
            return np.full(n, np.inf)

        cd = np.zeros(n)
        for j in range(score_matrix.shape[1]):
            order = np.argsort(score_matrix[:, j])
            cd[order[0]] = np.inf
            cd[order[-1]] = np.inf

            lo = score_matrix[order[0], j]
            hi = score_matrix[order[-1], j]
            if hi - lo < 1e-12:
                continue

            for i in range(1, n - 1):
                cd[order[i]] += (
                    score_matrix[order[i + 1], j] - score_matrix[order[i - 1], j]
                ) / (hi - lo)

        return cd

    def update_archive(self, positions, fits):
        candidates = list(self.archive)
        for pos, fit in zip(positions, fits):
            candidates.append((pos.copy(), (fit[0].copy(), fit[1])))

        non_dominated = []
        for i in range(len(candidates)):
            dominated = False
            for j in range(len(candidates)):
                if i != j and self.dominates(candidates[j][1], candidates[i][1]):
                    dominated = True
                    break
            if not dominated:
                non_dominated.append(candidates[i])

        if len(non_dominated) > self.archive_size:
            score_matrix = np.array([fit[0] for _, fit in non_dominated])
            cd = self.crowding_distance(score_matrix)
            keep_idx = np.argsort(cd)[::-1][:self.archive_size]
            non_dominated = [non_dominated[i] for i in keep_idx]

        self.archive = non_dominated

    def select_leader(self):
        if not self.archive:
            idx = np.random.randint(self.n_particles)
            return self.positions[idx].copy()

        if len(self.archive) == 1:
            return self.archive[0][0].copy()

        score_matrix = np.array([fit[0] for _, fit in self.archive])
        cd = self.crowding_distance(score_matrix)

        if np.all(np.isinf(cd)):
            idx = np.random.randint(len(self.archive))
            return self.archive[idx][0].copy()

        finite_vals = cd[np.isfinite(cd)]
        adjusted = np.where(np.isinf(cd), np.max(finite_vals) * 2.0, cd)
        prob = adjusted / np.sum(adjusted)
        idx = np.random.choice(len(self.archive), p=prob)
        return self.archive[idx][0].copy()

    def initialize(self):
        low = self.bounds[:, 0]
        high = self.bounds[:, 1]
        rng = np.random.default_rng(self.scn.seed + 11)

        self.positions = rng.uniform(low, high, size=(self.n_particles, self.n_var))
        self.velocities = rng.uniform(-0.2, 0.2, size=(self.n_particles, self.n_var))

        fits = []
        for p in self.positions:
            obj, pen, _ = simulate_swarm_fsm(p, self.scn)
            fits.append((obj, pen))

        self.pbest_positions = self.positions.copy()
        self.pbest_fits = [(f[0].copy(), f[1]) for f in fits]
        self.update_archive(self.positions, fits)

    def run(self):
        self.initialize()

        low = self.bounds[:, 0]
        high = self.bounds[:, 1]
        rng = np.random.default_rng(self.scn.seed + 22)

        for it in range(self.n_iterations):
            inertia = 0.9 - 0.5 * (it / max(1, self.n_iterations - 1))
            current_fits = []

            for i in range(self.n_particles):
                leader = self.select_leader()
                r1 = rng.random(self.n_var)
                r2 = rng.random(self.n_var)

                self.velocities[i] = (
                    inertia * self.velocities[i]
                    + 1.4 * r1 * (self.pbest_positions[i] - self.positions[i])
                    + 1.6 * r2 * (leader - self.positions[i])
                )

                self.velocities[i] = np.clip(self.velocities[i], -0.3, 0.3)
                self.positions[i] = np.clip(self.positions[i] + self.velocities[i], low, high)

                obj, pen, _ = simulate_swarm_fsm(self.positions[i], self.scn)
                fit = (obj, pen)
                current_fits.append(fit)

                if self.dominates(fit, self.pbest_fits[i]) or (
                    not self.dominates(self.pbest_fits[i], fit) and rng.random() < 0.4
                ):
                    self.pbest_positions[i] = self.positions[i].copy()
                    self.pbest_fits[i] = (obj.copy(), pen)

            self.update_archive(self.positions, current_fits)

            if it == 0 or (it + 1) % 5 == 0 or it == self.n_iterations - 1:
                best_pen = min(fit[1] for _, fit in self.archive) if self.archive else float("inf")
                print(
                    f"Iterasyon {it+1}/{self.n_iterations} | "
                    f"Arşiv: {len(self.archive)} | En düşük ceza: {best_pen:.2f}"
                )

        return self.archive


def select_representative_solution(archive, scn: Scenario):
    if not archive:
        return None

    rescored = []
    for pos, _fit in archive:
        obj, pen, _info = simulate_swarm_fsm(pos, scn)
        rescored.append((pos.copy(), (obj.copy(), pen)))

    ranked = sorted(
        rescored,
        key=lambda item: (
            item[1][1],
            item[1][0][3],
            item[1][0][2],
            item[1][0][1],
            item[1][0][0],
            item[1][0][4],
            item[1][0][5],
        )
    )
    return ranked[0]



def summarize_solution(best_weights, scn: Scenario):
    _, penalty, info = simulate_swarm_fsm(best_weights, scn)
    state_traj = info["state_traj"]
    state_counts = {STATE_NAMES[s]: int(np.sum(state_traj == s)) for s in STATE_NAMES}

    n_states = len(STATE_NAMES)
    transition_matrix = np.zeros((n_states, n_states), dtype=int)
    for t in range(1, scn.total_steps):
        prev_s = state_traj[t - 1]
        curr_s = state_traj[t]
        for i in range(scn.n_uav):
            transition_matrix[prev_s[i], curr_s[i]] += 1

    leader_usage = np.bincount(info["leader_idx_traj"], minlength=scn.n_uav)

    summary = {
        "Toplam Mesafe": round(info["total_distance"], 2),
        "Kapsanan Hücre": int(info["coverage_cells"]),
        "Kapsama Oranı": round(float(info.get("coverage_ratio", 0.0)), 3),
        "Doğrulanmış Gözlem": int(info["confirmed_observations"]),
        "Takip Edilen Hedef": int(info["tracked_targets"]),
        "Düşük Batarya Olayı": int(info["low_battery_events"]),
        "Ortalama Takip Sürekliliği": round(info["mean_tracking_continuity"], 3),
        "Lojistik Yakınlık": round(info["supply_penalty"], 2),
        "Toplam Ceza": round(penalty, 2),
        "Ortalama Bileşen Sayısı": round(float(np.mean(info["component_count_traj"])), 3),
        "Lider Ortalama Hedef Mesafesi": round(float(np.nanmean(info["leader_target_distance_log"])), 2),
        "Tracker Ortalama Hedef Mesafesi": round(float(np.nanmean(info["avg_tracker_target_distance_log"])), 2),
        "Minimum İHA-Hedef Mesafesi": round(float(np.nanmin(info["min_uav_target_distance_log"])), 2),
        "Hard İç Bant Min Mesafe": round(float(info.get("hard_min_target_distance", np.nan)), 2),
        "Hard İç Bant İhlal Sayısı": int(info.get("hard_standoff_breach_count", 0)),
        "Sürekli Görünürlük Skoru": round(float(info["visibility_quality"]), 3),
        "Sürekli Görev Skoru": round(float(info["mission_quality"]), 3),
        "Görünürlük Süreklilik Bonusu": round(float(info.get("visibility_continuity_bonus", 0.0)), 3),
    }

    penalty_logs = {
        "Çarpışma Cezası": round(info["penalty_collision"], 2),
        "Engel Cezası": round(info["penalty_obstacle"], 2),
        "İzolasyon Cezası": round(info["penalty_isolation"], 2),
        "Batarya Cezası": round(info["penalty_battery"], 2),
        "Durum Geçiş Cezası": round(info["penalty_state_switch"], 2),
        "Parçalanma Cezası": round(info["penalty_fragmentation"], 2),
        "Hard İç Bant Cezası": round(float(info.get("penalty_hard_standoff", 0.0)), 2),
        "LOITER Cezası": round(float(info.get("penalty_loiter", 0.0)), 2),
        "Görev Taban Cezası": round(float(info.get("penalty_task_floor", 0.0)), 2),
    }

    leader_logs = {f"İHA-{i+1} liderlik adımı": int(leader_usage[i]) for i in range(scn.n_uav)}

    target_distance_logs = {}
    for h in range(scn.n_targets):
        target_distance_logs[f"Hedef-{h+1} TRACK adımı"] = int(info["target_track_steps"][h])
        target_distance_logs[f"Hedef-{h+1} CONFIRM adımı"] = int(info["target_confirm_steps"][h])
        target_distance_logs[f"Hedef-{h+1} min İHA mesafesi"] = round(float(info["target_min_distance"][h]), 2)

    physical_logs = {
        "Kanat Açıklığı (m)": scn.wingspan_m,
        "Gövde Uzunluğu (m)": scn.fuselage_length_m,
        "Emniyet Diski Yarıçapı (m)": scn.safety_disk_radius_m,
        "Min Güvenli Yan Mesafe (m)": scn.min_lateral_clearance_m,
        "Min Güvenli Boyuna Mesafe (m)": scn.min_longitudinal_clearance_m,
        "Min Takip Aralığı (m)": scn.min_tracking_standoff_m,
        "Hard İç Bant (m)": scn.hard_confirm_inner_band_m,
        "Min Dönüş Yarıçapı (m)": scn.min_turn_radius_m,
    }

    return summary, state_counts, transition_matrix, info, penalty_logs, leader_logs, target_distance_logs, physical_logs


def robustness_benchmark(best_weights, base_scn: Scenario, trial_seeds=(11, 22, 33, 44, 55)):
    rows = []

    for seed in trial_seeds:
        scn = Scenario(
            n_uav=base_scn.n_uav,
            n_targets=base_scn.n_targets,
            n_obstacles=base_scn.n_obstacles,
            n_supply=base_scn.n_supply,
            map_min=base_scn.map_min,
            map_max=base_scn.map_max,
            dt=base_scn.dt,
            total_steps=base_scn.total_steps,
            seed=int(seed),
            uav_max_speed=base_scn.uav_max_speed,
            uav_max_acc=base_scn.uav_max_acc,
            wingspan_m=base_scn.wingspan_m,
            fuselage_length_m=base_scn.fuselage_length_m,
            safety_disk_radius_m=base_scn.safety_disk_radius_m,
            min_turn_radius_m=base_scn.min_turn_radius_m,
            min_tracking_standoff_m=base_scn.min_tracking_standoff_m,
            target_speed_min=base_scn.target_speed_min,
            target_speed_max=base_scn.target_speed_max,
            detect_radius=base_scn.detect_radius,
            confirm_radius=base_scn.confirm_radius,
            confirm_steps_required=base_scn.confirm_steps_required,
            target_memory_steps=base_scn.target_memory_steps,
            safe_distance=base_scn.safe_distance,
            neighbor_radius=base_scn.neighbor_radius,
            communication_radius=base_scn.communication_radius,
            obstacle_margin=base_scn.obstacle_margin,
            cover_grid_size=base_scn.cover_grid_size,
            search_noise=base_scn.search_noise,
            battery_capacity=base_scn.battery_capacity,
            battery_low_threshold=base_scn.battery_low_threshold,
            battery_consumption_per_step=base_scn.battery_consumption_per_step,
            resupply_radius=base_scn.resupply_radius,
            resupply_wait_steps=base_scn.resupply_wait_steps,
            return_energy_margin=base_scn.return_energy_margin,
            return_energy_factor=base_scn.return_energy_factor,
            track_cover_scale=base_scn.track_cover_scale,
            confirm_cover_scale=base_scn.confirm_cover_scale,
            leader_selection_mode=base_scn.leader_selection_mode,
            formation_enabled=base_scn.formation_enabled,
            formation_mode=base_scn.formation_mode,
            formation_spacing_long=base_scn.formation_spacing_long,
            formation_spacing_lat=base_scn.formation_spacing_lat,
            formation_arc_radius=base_scn.formation_arc_radius,
            formation_arc_angle_deg=base_scn.formation_arc_angle_deg,
            formation_search_blend=base_scn.formation_search_blend,
            formation_track_blend=base_scn.formation_track_blend,
            formation_confirm_blend=base_scn.formation_confirm_blend,
            formation_relax_medium_threshold=base_scn.formation_relax_medium_threshold,
            formation_relax_high_threshold=base_scn.formation_relax_high_threshold,
            formation_relax_medium_scale=base_scn.formation_relax_medium_scale,
            formation_relax_min_scale=base_scn.formation_relax_min_scale,
            leader_min_hold_steps=base_scn.leader_min_hold_steps,
            leader_hysteresis_distance_margin=base_scn.leader_hysteresis_distance_margin,
            leader_hysteresis_battery_margin=base_scn.leader_hysteresis_battery_margin,
            search_guidance_gain=base_scn.search_guidance_gain,
            search_guidance_blend=base_scn.search_guidance_blend,
        )

        _, penalty, info = simulate_swarm_fsm(best_weights, scn)
        rows.append([
            seed,
            info["total_distance"],
            info["coverage_cells"],
            info.get("coverage_ratio", 0.0),
            info["confirmed_observations"],
            info["tracked_targets"],
            info["supply_penalty"],
            info["low_battery_events"],
            info["mean_tracking_continuity"],
            penalty,
            float(np.mean(info["component_count_traj"])),
        ])

    data = np.array(rows, dtype=float)
    return {
        "columns": [
            "seed",
            "total_distance",
            "coverage_cells",
            "coverage_ratio",
            "confirmed_observations",
            "tracked_targets",
            "supply_penalty",
            "low_battery_events",
            "tracking_continuity",
            "penalty",
            "mean_components",
        ],
        "rows": rows,
        "mean": np.mean(data[:, 1:], axis=0),
        "std": np.std(data[:, 1:], axis=0),
    }



def get_base_target_colors(n_targets):
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n_targets)]


def target_display_colors(scn: Scenario, completed_mask):
    base_colors = get_base_target_colors(len(completed_mask))
    return [
        scn.completed_target_color if bool(completed_mask[h]) else base_colors[h]
        for h in range(len(completed_mask))
    ]


def rgba_with_alpha(color, alpha):
    rgba = list(plt.matplotlib.colors.to_rgba(color))
    rgba[-1] = alpha
    return tuple(rgba)


def plot_solution(best_weights, scn: Scenario):
    _, penalty, info = simulate_swarm_fsm(best_weights, scn)
    uav_traj = info["uav_traj"]
    target_traj = info["target_traj"]
    leader_idx_traj = info["leader_idx_traj"]

    fig, ax = plt.subplots(figsize=(11, 9))
    for center, radius in zip(scn.obstacle_centers, scn.obstacle_radii):
        circle = plt.Circle(center, radius, alpha=0.25)
        ax.add_patch(circle)

    ax.scatter(scn.supply_points[:, 0], scn.supply_points[:, 1], marker="P", s=140, label="İkmal Noktaları")

    target_confirmed_ever = info.get("target_confirmed_ever", np.zeros(scn.n_targets, dtype=bool))
    target_completion_step = info.get("target_completion_step", np.full(scn.n_targets, -1, dtype=int))
    base_target_colors = get_base_target_colors(scn.n_targets)

    for h in range(scn.n_targets):
        ax.scatter(
            scn.target_start[h, 0],
            scn.target_start[h, 1],
            marker=scn.active_target_marker,
            s=150,
            color=rgba_with_alpha(base_target_colors[h], scn.active_target_alpha),
            edgecolors="none",
            linewidths=0.0,
            label="Hedef Başlangıçları" if h == 0 else None,
            zorder=5,
        )

    for i in range(scn.n_uav):
        ax.plot(uav_traj[:, i, 0], uav_traj[:, i, 1], linewidth=1.7, label=f"İHA-{i+1}")
        ax.scatter(uav_traj[0, i, 0], uav_traj[0, i, 1], s=25)

    leader_xy = np.array([uav_traj[t, leader_idx_traj[t], :] for t in range(scn.total_steps)])
    ax.plot(leader_xy[:, 0], leader_xy[:, 1], color="black", linewidth=2.5, linestyle=":", label="Lider İzi")

    for h in range(scn.n_targets):
        completion_step = int(target_completion_step[h])
        is_done = completion_step >= 0
        if is_done:
            if completion_step > 0:
                ax.plot(
                    target_traj[:completion_step + 1, h, 0],
                    target_traj[:completion_step + 1, h, 1],
                    linestyle="--",
                    linewidth=2.0,
                    alpha=0.88,
                    color=base_target_colors[h],
                )
            done_xy = target_traj[completion_step, h]
            ax.scatter(
                done_xy[0],
                done_xy[1],
                marker=scn.completed_target_marker,
                s=150,
                color=rgba_with_alpha(scn.completed_target_color, scn.completed_target_alpha),
                edgecolors=scn.completed_target_edge_color,
                linewidths=1.1,
                zorder=6,
                label=f"Hedef-{h+1} (Tamamlandı)",
            )
            ax.text(
                done_xy[0] + 1.4,
                done_xy[1] + 1.2,
                scn.completed_target_label_text,
                fontsize=8,
                color=scn.completed_target_edge_color,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=scn.completed_target_edge_color, alpha=0.65),
                zorder=7,
            )
        else:
            ax.plot(
                target_traj[:, h, 0],
                target_traj[:, h, 1],
                linestyle="--",
                linewidth=2.2,
                alpha=scn.active_target_alpha,
                color=base_target_colors[h],
                label=f"Hedef-{h+1} (Aktif)",
            )

    proxy_handles = [
        Line2D([0], [0], marker=scn.active_target_marker, color="none",
               markerfacecolor=rgba_with_alpha(base_target_colors[0], scn.active_target_alpha),
               markeredgecolor="none", markersize=10, label="Aktif Hedef"),
        Line2D([0], [0], marker=scn.completed_target_marker, color="none",
               markerfacecolor=rgba_with_alpha(scn.completed_target_color, scn.completed_target_alpha),
               markeredgecolor=scn.completed_target_edge_color, markersize=10, label="Tamamlanan Hedef"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    handles.extend(proxy_handles)
    labels.extend([h.get_label() for h in proxy_handles])

    ax.set_xlim(scn.map_min, scn.map_max)
    ax.set_ylim(scn.map_min, scn.map_max)
    ax.grid(True)
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.set_title(
        f"Lider-Takipçi Formasyonlu Çözüm ({scn.formation_mode})\n"
        f"Mesafe={info['total_distance']:.1f}, "
        f"Kapsama={info['coverage_cells']} ({100.0 * info.get('coverage_ratio', 0.0):.1f}%), "
        f"Doğrulanmış Gözlem={info['confirmed_observations']}, "
        f"Takip Edilen Hedef={info['tracked_targets']}, "
        f"Ceza={penalty:.1f}"
    )
    plt.tight_layout()
    plt.show()

def plot_coverage_heatmap(best_weights, scn: Scenario):
    _, _, info = simulate_swarm_fsm(best_weights, scn)
    heat = info["coverage_heat"]

    plt.figure(figsize=(7, 6))
    plt.imshow(
        heat.T,
        origin="lower",
        extent=[scn.map_min, scn.map_max, scn.map_min, scn.map_max],
        aspect="auto",
    )
    plt.colorbar(label="Ziyaret Yoğunluğu")
    plt.title("Alan Kapsama Isı Haritası")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.show()


def plot_state_statistics(best_weights, scn: Scenario):
    _, _, info = simulate_swarm_fsm(best_weights, scn)
    state_traj = info["state_traj"]
    n_states = len(STATE_NAMES)
    counts = np.zeros((scn.total_steps, n_states), dtype=int)

    for s in range(n_states):
        counts[:, s] = np.sum(state_traj == s, axis=1)

    plt.figure(figsize=(10, 5))
    for s in range(n_states):
        plt.plot(counts[:, s], linewidth=2, label=STATE_NAMES[s])

    plt.title("Zaman İçinde İHA Görev Durumları")
    plt.xlabel("Adım")
    plt.ylabel("İHA Sayısı")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_battery_statistics(best_weights, scn: Scenario):
    _, _, info = simulate_swarm_fsm(best_weights, scn)
    battery_traj = info["battery_traj"]

    plt.figure(figsize=(10, 5))
    for i in range(scn.n_uav):
        plt.plot(battery_traj[:, i], linewidth=1.8, label=f"İHA-{i+1}")

    plt.axhline(
        scn.battery_capacity * scn.battery_low_threshold,
        linestyle="--",
        linewidth=2,
        label="Düşük Batarya Eşiği",
    )
    plt.title("İHA Batarya Seviyeleri")
    plt.xlabel("Adım")
    plt.ylabel("Batarya")
    plt.grid(True)
    plt.legend(loc="upper right", ncol=2)
    plt.tight_layout()
    plt.show()


def plot_transition_matrix(best_weights, scn: Scenario):
    _, _, transition_matrix, _, _, _, _, _ = summarize_solution(best_weights, scn)

    plt.figure(figsize=(7, 6))
    plt.imshow(transition_matrix, aspect="auto")
    plt.colorbar(label="Geçiş Sayısı")
    n_states = len(STATE_NAMES)
    plt.xticks(range(n_states), [STATE_NAMES[i] for i in range(n_states)], rotation=45)
    plt.yticks(range(n_states), [STATE_NAMES[i] for i in range(n_states)])
    plt.xlabel("Sonraki Durum")
    plt.ylabel("Önceki Durum")
    plt.title("Görev Durumu Geçiş Matrisi")
    plt.tight_layout()
    plt.show()


def plot_penalty_breakdown(best_weights, scn: Scenario):
    _, _, _, _, penalty_logs, _, _, _ = summarize_solution(best_weights, scn)
    names = list(penalty_logs.keys())
    values = list(penalty_logs.values())

    plt.figure(figsize=(9, 5))
    plt.bar(names, values)
    plt.xticks(rotation=30, ha="right")
    plt.title("Ceza Bileşenleri Ayrışımı")
    plt.tight_layout()
    plt.show()



def plot_leader_timeline(best_weights, scn: Scenario):
    _, _, info = simulate_swarm_fsm(best_weights, scn)
    leader_idx_traj = info["leader_idx_traj"]

    plt.figure(figsize=(10, 4))
    plt.plot(leader_idx_traj + 1, linewidth=2)
    plt.yticks(range(1, scn.n_uav + 1))
    plt.xlabel("Adım")
    plt.ylabel("Lider İHA")
    plt.title(f"Zaman İçinde Lider Seçimi ({scn.leader_selection_mode})")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_target_distance_logs(best_weights, scn: Scenario):
    _, _, info = simulate_swarm_fsm(best_weights, scn)
    plt.figure(figsize=(10, 5))
    plt.plot(info["leader_target_distance_log"], linewidth=2, label="Lider-Hedef Mesafesi")
    plt.plot(info["avg_tracker_target_distance_log"], linewidth=2, label="Ortalama Tracker-Hedef Mesafesi")
    plt.plot(info["min_uav_target_distance_log"], linewidth=2, label="Minimum İHA-Hedef Mesafesi")
    plt.axhline(scn.min_tracking_standoff_m, linestyle="--", linewidth=2, label="Min Takip Aralığı")
    plt.xlabel("Adım")
    plt.ylabel("Mesafe")
    plt.title("Hedef Mesafe Logları")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()




def compare_leader_selection_modes(best_weights, base_scn: Scenario):
    modes = [
        "lowest_battery_active",
        "highest_battery_active",
        "closest_to_target_with_energy",
    ]
    rows = []
    for mode in modes:
        scn = Scenario(
            n_uav=base_scn.n_uav,
            n_targets=base_scn.n_targets,
            n_obstacles=base_scn.n_obstacles,
            n_supply=base_scn.n_supply,
            map_min=base_scn.map_min,
            map_max=base_scn.map_max,
            dt=base_scn.dt,
            total_steps=base_scn.total_steps,
            seed=base_scn.seed,
            uav_max_speed=base_scn.uav_max_speed,
            uav_max_acc=base_scn.uav_max_acc,
            wingspan_m=base_scn.wingspan_m,
            fuselage_length_m=base_scn.fuselage_length_m,
            safety_disk_radius_m=base_scn.safety_disk_radius_m,
            min_turn_radius_m=base_scn.min_turn_radius_m,
            min_tracking_standoff_m=base_scn.min_tracking_standoff_m,
            target_speed_min=base_scn.target_speed_min,
            target_speed_max=base_scn.target_speed_max,
            detect_radius=base_scn.detect_radius,
            confirm_radius=base_scn.confirm_radius,
            confirm_steps_required=base_scn.confirm_steps_required,
            target_memory_steps=base_scn.target_memory_steps,
            safe_distance=base_scn.safe_distance,
            neighbor_radius=base_scn.neighbor_radius,
            communication_radius=base_scn.communication_radius,
            obstacle_margin=base_scn.obstacle_margin,
            cover_grid_size=base_scn.cover_grid_size,
            search_noise=base_scn.search_noise,
            battery_capacity=base_scn.battery_capacity,
            battery_low_threshold=base_scn.battery_low_threshold,
            battery_consumption_per_step=base_scn.battery_consumption_per_step,
            resupply_radius=base_scn.resupply_radius,
            resupply_wait_steps=base_scn.resupply_wait_steps,
            return_energy_margin=base_scn.return_energy_margin,
            return_energy_factor=base_scn.return_energy_factor,
            track_cover_scale=base_scn.track_cover_scale,
            confirm_cover_scale=base_scn.confirm_cover_scale,
            leader_selection_mode=mode,
            formation_enabled=base_scn.formation_enabled,
            formation_mode=base_scn.formation_mode,
            formation_spacing_long=base_scn.formation_spacing_long,
            formation_spacing_lat=base_scn.formation_spacing_lat,
            formation_arc_radius=base_scn.formation_arc_radius,
            formation_arc_angle_deg=base_scn.formation_arc_angle_deg,
            formation_search_blend=base_scn.formation_search_blend,
            formation_track_blend=base_scn.formation_track_blend,
            formation_confirm_blend=base_scn.formation_confirm_blend,
            formation_relax_medium_threshold=base_scn.formation_relax_medium_threshold,
            formation_relax_high_threshold=base_scn.formation_relax_high_threshold,
            formation_relax_medium_scale=base_scn.formation_relax_medium_scale,
            formation_relax_min_scale=base_scn.formation_relax_min_scale,
            leader_min_hold_steps=base_scn.leader_min_hold_steps,
            leader_hysteresis_distance_margin=base_scn.leader_hysteresis_distance_margin,
            leader_hysteresis_battery_margin=base_scn.leader_hysteresis_battery_margin,
            search_guidance_gain=base_scn.search_guidance_gain,
            search_guidance_blend=base_scn.search_guidance_blend,
        )
        _, penalty, info = simulate_swarm_fsm(best_weights, scn)
        rows.append({
            "mode": mode,
            "tracked_targets": int(info["tracked_targets"]),
            "confirmed_observations": int(info["confirmed_observations"]),
            "penalty_obstacle": round(float(info["penalty_obstacle"]), 2),
            "coverage_cells": int(info["coverage_cells"]),
            "mean_tracking_continuity": round(float(info["mean_tracking_continuity"]), 3),
            "total_penalty": round(float(penalty), 2),
        })
    return rows


def print_leader_selection_comparison(best_weights, scn: Scenario):
    rows = compare_leader_selection_modes(best_weights, scn)
    print("-" * 110)
    header = f"{'Mod':32} | {'TakipEdilen':>11} | {'DoğrGözlem':>11} | {'EngelCeza':>10} | {'Kapsama':>8} | {'TakipSürekl.':>12} | {'ToplamCeza':>10}"
    print(header)
    print("-" * 110)
    for r in rows:
        print(f"{r['mode']:32} | {r['tracked_targets']:>11} | {r['confirmed_observations']:>11} | {r['penalty_obstacle']:>10.2f} | {r['coverage_cells']:>8} | {r['mean_tracking_continuity']:>12.3f} | {r['total_penalty']:>10.2f}")
    return rows

def plot_robustness_benchmark(best_weights, scn: Scenario):
    bench = robustness_benchmark(best_weights, scn)
    metric_names = bench["columns"][1:]
    mean_vals = bench["mean"]
    std_vals = bench["std"]
    x = np.arange(len(metric_names))

    plt.figure(figsize=(12, 5))
    plt.bar(x, mean_vals)
    plt.errorbar(x, mean_vals, yerr=std_vals, fmt='none')
    plt.xticks(x, metric_names, rotation=45, ha="right")
    plt.title("Çok Senaryolu Dayanıklılık Analizi (Ortalama ± Std)")
    plt.tight_layout()
    plt.show()


def animate_solution(best_weights, scn: Scenario, frame_stride=1):
    _, _, info = simulate_swarm_fsm(best_weights, scn)
    uav_traj = info["uav_traj"]
    target_traj = info["target_traj"]
    state_traj = info["state_traj"]
    leader_idx_traj = info["leader_idx_traj"]

    frame_indices = list(range(0, scn.total_steps, max(frame_stride, 1)))

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_xlim(scn.map_min, scn.map_max)
    ax.set_ylim(scn.map_min, scn.map_max)
    ax.set_title("Sürü Simülasyonu Animasyonu")
    ax.grid(True)

    target_completed_history = info.get("target_completed_history", np.zeros((scn.total_steps, scn.n_targets), dtype=bool))
    target_completion_step = info.get("target_completion_step", np.full(scn.n_targets, -1, dtype=int))
    base_target_colors = get_base_target_colors(scn.n_targets)

    for center, radius in zip(scn.obstacle_centers, scn.obstacle_radii):
        circle = plt.Circle(center, radius, alpha=0.25)
        ax.add_patch(circle)

    ax.scatter(scn.supply_points[:, 0], scn.supply_points[:, 1], marker="P", s=120)

    uav_scatter = ax.scatter([], [], s=50)
    active_target_scatter = ax.scatter([], [], marker=scn.active_target_marker, s=95)
    done_target_scatter = ax.scatter([], [], marker=scn.completed_target_marker, s=105,
                                     edgecolors=scn.completed_target_edge_color, linewidths=0.9)
    leader_scatter = ax.scatter([], [], marker="*", s=220)
    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")
    target_texts = [
        ax.text(0.0, 0.0, "", fontsize=8, color=scn.completed_target_edge_color,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=scn.completed_target_edge_color, alpha=0.65),
                visible=False)
        for _ in range(scn.n_targets)
    ]

    def update(frame_idx):
        t = frame_indices[frame_idx]
        uav_scatter.set_offsets(uav_traj[t])
        leader_scatter.set_offsets(uav_traj[t, leader_idx_traj[t]][None, :])

        active_offsets = []
        active_colors = []
        done_offsets = []
        done_colors = []

        for h in range(scn.n_targets):
            completion_step = int(target_completion_step[h])
            is_done_now = completion_step >= 0 and t >= completion_step and bool(target_completed_history[t, h])
            if is_done_now:
                pos = target_traj[completion_step, h]
                done_offsets.append(pos)
                done_colors.append(rgba_with_alpha(scn.completed_target_color, scn.completed_target_alpha))
                target_texts[h].set_position((pos[0] + 1.3, pos[1] + 1.0))
                target_texts[h].set_text(scn.completed_target_label_text)
                target_texts[h].set_visible(True)
            else:
                pos = target_traj[t, h]
                active_offsets.append(pos)
                active_colors.append(rgba_with_alpha(base_target_colors[h], scn.active_target_alpha))
                target_texts[h].set_visible(False)

        active_target_scatter.set_offsets(np.array(active_offsets) if active_offsets else np.empty((0, 2)))
        done_target_scatter.set_offsets(np.array(done_offsets) if done_offsets else np.empty((0, 2)))
        active_target_scatter.set_facecolors(active_colors if active_colors else [])
        done_target_scatter.set_facecolors(done_colors if done_colors else [])

        state_counts = {STATE_NAMES[s]: int(np.sum(state_traj[t] == s)) for s in STATE_NAMES}
        time_text.set_text(
            f"Adım: {t}\n"
            f"Lider: İHA-{leader_idx_traj[t]+1}\n"
            f"S:{state_counts['SEARCH']} "
            f"T:{state_counts['TRACK']} "
            f"C:{state_counts['CONFIRM']} "
            f"R:{state_counts['RETURN']} "
            f"RS:{state_counts['RESUPPLY']}"
        )
        return [uav_scatter, active_target_scatter, done_target_scatter, leader_scatter, time_text, *target_texts]

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=800, blit=False, repeat=True)
    plt.show()
    return anim



if __name__ == "__main__":
    scn = Scenario()

    optimizer = WeightMOPSO(
        scenario=scn,
        n_particles=20,
        n_iterations=28,
        archive_size=22,
    )

    archive = optimizer.run()

    if not archive:
        print("Arşiv boş. Uygun çözüm bulunamadı.")
        raise SystemExit(0)

    selected = select_representative_solution(archive, scn)
    best_weights, (_, best_pen) = selected
    summary, state_counts, transition_matrix, info, penalty_logs, leader_logs, target_distance_logs, physical_logs = summarize_solution(best_weights, scn)

    print("\nSeçilen temsilci çözüm:")
    print("-" * 95)
    print("Ağırlıklar [sep, align, coh, target, obst, cover, mission, noise, return, orbit, form]:")
    print(np.round(best_weights, 3))
    print(f"Formasyon Modu                  : {scn.formation_mode}")
    print(f"Lider Seçim Modu                : {scn.leader_selection_mode}")
    print(f"Toplam Mesafe                   : {summary['Toplam Mesafe']:.2f}")
    print(f"Kapsanan Hücre                  : {summary['Kapsanan Hücre']}")
    print(f"Kapsama Oranı                   : {summary['Kapsama Oranı']}")
    print(f"Doğrulanmış Gözlem              : {summary['Doğrulanmış Gözlem']}")
    print(f"Takip Edilen Hedef              : {summary['Takip Edilen Hedef']} / {scn.n_targets}")
    print(f"Lojistik Yakınlık               : {summary['Lojistik Yakınlık']:.2f}")
    print(f"Düşük Batarya Olayı             : {summary['Düşük Batarya Olayı']}")
    print(f"Toplam Ceza                     : {summary['Toplam Ceza']:.2f}")
    print(f"Sürekli Görünürlük Skoru        : {summary['Sürekli Görünürlük Skoru']}")
    print(f"Sürekli Görev Skoru             : {summary['Sürekli Görev Skoru']}")

    print("\nFiziksel Model:")
    for k, v in physical_logs.items():
        print(f"- {k:30}: {v}")

    print("\nÖzet Metrikler:")
    for k, v in summary.items():
        print(f"- {k:30}: {v}")

    print("\nCeza Logları:")
    for k, v in penalty_logs.items():
        print(f"- {k:30}: {v}")

    print("\nHedef Mesafe / Takip Logları:")
    for k, v in target_distance_logs.items():
        print(f"- {k:30}: {v}")

    print("\nDurum Kullanım Sayıları:")
    for k, v in state_counts.items():
        print(f"- {k:12}: {v}")

    print("\nLider Logları:")
    for k, v in leader_logs.items():
        print(f"- {k:24}: {v}")

    plot_solution(best_weights, scn)
    plot_coverage_heatmap(best_weights, scn)
    plot_state_statistics(best_weights, scn)
    plot_battery_statistics(best_weights, scn)
    plot_transition_matrix(best_weights, scn)
    plot_penalty_breakdown(best_weights, scn)
    plot_leader_timeline(best_weights, scn)
    plot_target_distance_logs(best_weights, scn)
    plot_robustness_benchmark(best_weights, scn)
    animate_solution(best_weights, scn, frame_stride=1)