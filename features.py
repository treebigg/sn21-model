"""SN21 feature extraction: ONE implementation for training and for the container.

Pure stdlib (no numpy) so the container path and the training path cannot drift.
Every feature is read from the episode payload as served (built as of the end of
the change window), so nothing here can see the outcome.
"""
import math
import re
from datetime import datetime

NAN = float("nan")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_OUT_BAND = {"<-50%": -0.7, "-50..-20%": -0.35, "-20..-5%": -0.125, "-5..+5%": 0.0,
             "+5..+20%": 0.125, "+20..+50%": 0.35, "+50%+": 0.8}


def band(v):
    """Ordinal value of a banded string ('5-20%', '<1%', 'p40-50', '200+', ...)."""
    if v is None:
        return NAN
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v)
    if s.startswith("none"):
        return 999.0
    m = _NUM.search(s)
    if not m:
        return NAN
    x = abs(float(m.group()))
    return x / 2.0 if s.startswith("<") else x


def num(v):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    return NAN


def _mean(a):
    return sum(a) / len(a) if a else 0.0


def _lr(a, b, eps):
    """log ratio with an additive floor; NaN when both sides are empty."""
    if a <= 0 and b <= 0:
        return NAN
    return math.log((a + eps) / (b + eps))


def _sum_series(camps, key, scale=1.0):
    out = None
    for c in camps.values():
        arr = c.get(key) or []
        if out is None:
            out = [0.0] * len(arr)
        if len(arr) > len(out):
            out = [0.0] * (len(arr) - len(out)) + out
        off = len(out) - len(arr)
        for i, v in enumerate(arr):
            if v is not None:
                out[off + i] += float(v) * scale
    return out or []


def _slope(a):
    n = len(a)
    if n < 3:
        return NAN
    mx = (n - 1) / 2.0
    my = _mean(a)
    if my <= 0:
        return NAN
    sxy = sum((i - mx) * (v - my) for i, v in enumerate(a))
    sxx = sum((i - mx) ** 2 for i in range(n))
    return sxy / sxx / my


def series_features(f, name, s, eps_frac=0.02):
    """Level, momentum and volatility of one 60-day pre-window series."""
    if not s:
        return
    m3, m7, m14, m28 = _mean(s[-3:]), _mean(s[-7:]), _mean(s[-14:]), _mean(s[-28:])
    p28 = _mean(s[-56:-28]) if len(s) >= 56 else NAN
    m60 = _mean(s)
    eps = eps_frac * m60 + 1e-9
    f[name + "_b28"] = math.log1p(m28)
    f[name + "_last"] = _lr(s[-1], m28, eps)
    f[name + "_r3"] = _lr(m3, m28, eps)
    f[name + "_r7"] = _lr(m7, m28, eps)
    f[name + "_r14"] = _lr(m14, m28, eps)
    f[name + "_r7_14"] = _lr(m7, _mean(s[-14:-7]), eps)
    f[name + "_rp28"] = _lr(m28, p28, eps) if p28 == p28 else NAN
    f[name + "_r21_28"] = _lr(_mean(s[-21:]), m28, eps)
    f[name + "_w4"] = _lr(_mean(s[-28:-21]), m28, eps)   # the week that leaves a 28d mean first
    f[name + "_nz28"] = sum(1 for v in s[-28:] if v > 0)
    f[name + "_nz7"] = sum(1 for v in s[-7:] if v > 0)
    if m28 > 0:
        var = _mean([(v - m28) ** 2 for v in s[-28:]])
        f[name + "_cv28"] = math.sqrt(var) / m28
        f[name + "_max28"] = max(s[-28:]) / m28
        f[name + "_d7"] = m7 / m28 - 1.0        # naive "last week persists" delta
        f[name + "_d3"] = m3 / m28 - 1.0
        f[name + "_d14"] = m14 / m28 - 1.0
        nzv = [v for v in s[-28:] if v > 0]
        f[name + "_dnz"] = m7 / _mean(nzv) - 1.0
    f[name + "_slope28"] = _slope(s[-28:])
    f[name + "_slope14"] = _slope(s[-14:])
    # leading zeros = how long the campaign has had data inside the 60 days
    lead = 0
    for v in s:
        if v > 0:
            break
        lead += 1
    f[name + "_lead0"] = lead
    trail = 0
    for v in reversed(s):
        if v > 0:
            break
        trail += 1
    f[name + "_trail0"] = trail


def baseline_conversions(payload):
    """Daily conversions in the 28 days before the change (rule 4's expectation)."""
    camps = (payload.get("pre_window") or {}).get("campaigns") or {}
    conv = _sum_series(camps, "conversions")
    return _mean(conv[-28:]) if conv else 0.0


def extract(rec):
    """Episode record (served payload, or a training record's `input`) -> flat dict.

    Keys starting with c_ are categorical strings; everything else is numeric.
    """
    inner = rec.get("input") if isinstance(rec.get("input"), dict) else rec
    p = inner.get("payload") or inner
    f = {}
    tk = str(inner.get("transition_key") or
             ((p.get("action_bundle") or {}).get("bundle_summary") or {}).get("transition_key") or "")
    f["tk_shared"] = 1.0 if "SHARED_" in tk else 0.0
    tk = tk.replace("SHARED_", "")
    f["c_tk"] = tk
    parts = tk.split(":")
    composite = parts[0] == "COMPOSITE"
    f["c_tk_family"] = parts[0]
    if parts[0] == "COMPOSITE" and len(parts) > 1:
        dom = parts[1].split("+")
        f["c_tk_dom"] = dom[0]
        f["tk_extra"] = band(dom[1]) if len(dom) > 1 else 0.0
    else:
        f["c_tk_dom"] = parts[0]
        f["tk_extra"] = 0.0
    f["tk_up"] = 1.0 if ":up" in tk else (-1.0 if ":down" in tk else 0.0)
    f["tk_large"] = 1.0 if "_large" in tk else 0.0

    # ---- pre-window series --------------------------------------------------
    pw = p.get("pre_window") or {}
    camps = pw.get("campaigns") or {}
    cost = _sum_series(camps, "cost_micros", 1e-6)
    conv = _sum_series(camps, "conversions")
    val = _sum_series(camps, "conversion_value_micros", 1e-6)
    clicks = _sum_series(camps, "clicks")
    impr = _sum_series(camps, "impressions")
    f["n_campaigns"] = len(camps)
    series_features(f, "cost", cost)
    series_features(f, "conv", conv, 0.05)
    series_features(f, "clk", clicks)
    series_features(f, "imp", impr)
    series_features(f, "val", val, 0.05)
    # the result compares daily averages over the days that HAVE a row, so describe the series on active days too
    act = [1 if (i_ > 0 or c_ > 0) else 0 for i_, c_ in zip(impr, cost)] if len(impr) == len(cost) else [1 if c_ > 0 else 0 for c_ in cost]
    if act:
        f["act_n7"], f["act_n14"], f["act_n28"] = sum(act[-7:]), sum(act[-14:]), sum(act[-28:])
        for nm, sr in (("cost", cost), ("conv", conv), ("clk", clicks)):
            if len(sr) != len(act):
                continue
            def am(lo, hi=None):
                xs = [v for v, a_ in zip(sr[lo:hi], act[lo:hi]) if a_]
                return _mean(xs) if xs else NAN
            a3, a7, a14, a28 = am(-3), am(-7), am(-14), am(-28)
            if a28 == a28:
                e_ = 0.02 * a28 + 1e-9
                f[nm + "_act_b"] = math.log1p(a28)
                for tag_, v_ in (("3", a3), ("7", a7), ("14", a14)):
                    f[nm + "_act_r" + tag_] = math.log((v_ + e_) / (a28 + e_)) if v_ == v_ else NAN
                if a28 > 0 and a7 == a7:
                    f[nm + "_act_d7"] = a7 / a28 - 1.0
                pv = am(-56, -28) if len(sr) >= 56 else NAN
                f[nm + "_act_rp"] = math.log((a28 + e_) / (pv + e_)) if pv == pv else NAN
                xs = [v for v, a_ in zip(sr[-28:], act[-28:]) if a_]
                if len(xs) >= 3 and a28 > 0:
                    f[nm + "_act_cv"] = math.sqrt(_mean([(v - a28) ** 2 for v in xs])) / a28
                    f[nm + "_act_lastv"] = xs[-1] / a28
        # gaps between active days: an intermittent campaign's next 7 days may hold very few rows
        runs, cur = [], 0
        for a_ in act[-28:]:
            if a_:
                if cur: runs.append(cur)
                cur = 0
            else:
                cur += 1
        f["act_gap_max"] = max(runs + [cur])
        f["act_gap_now"] = cur
    c28, k28, v28 = sum(cost[-28:]), sum(conv[-28:]), sum(val[-28:])
    f["conv_sum7"], f["conv_sum14"], f["conv_sum28"], f["conv_sum60"] = (
        sum(conv[-7:]), sum(conv[-14:]), k28, sum(conv))
    f["b_conv_daily"] = k28 / 28.0
    if k28 > 0:
        cpa28 = c28 / k28
        f["cpa28"] = math.log1p(cpa28)
        for n in (7, 14):
            kn = sum(conv[-n:])
            f["cpa_r%d" % n] = math.log((sum(cost[-n:]) / kn) / cpa28) if kn > 0 and cpa28 > 0 and sum(cost[-n:]) > 0 else NAN
        if len(conv) >= 56 and sum(conv[-56:-28]) > 0 and sum(cost[-56:-28]) > 0 and cpa28 > 0:
            f["cpa_rp28"] = math.log(cpa28 / (sum(cost[-56:-28]) / sum(conv[-56:-28])))
        # conversions arrive in lumps: dispersion of the daily count
        f["conv_days28"] = sum(1 for v in conv[-28:] if v > 0)
        f["conv_max_share"] = max(conv[-28:]) / k28
    if c28 > 0:
        f["roas28"] = v28 / c28
        f["cvr28"] = k28 / max(sum(clicks[-28:]), 1.0)
        f["cpc28"] = math.log1p(c28 / max(sum(clicks[-28:]), 1.0))
        f["ctr28"] = sum(clicks[-28:]) / max(sum(impr[-28:]), 1.0)
        f["cpc_r7"] = _lr(sum(cost[-7:]) / max(sum(clicks[-7:]), 1.0), c28 / max(sum(clicks[-28:]), 1.0), 1e-6)
    f["has_value"] = 1.0 if v28 > 0 else 0.0
    ish = []
    for c in camps.values():
        ish = [x for x in (c.get("impression_share") or []) if x is not None]
        f["c_bid"] = str(c.get("bid_strategy_type"))
        f["c_ctype"] = str(c.get("campaign_type"))
    if ish:
        f["is7"], f["is28"] = _mean(ish[-7:]), _mean(ish[-28:])
        f["is_d"] = f["is7"] - f["is28"]
    # weekday profile of cost: the 7-day horizon covers each weekday once, but a
    # short pre-window tail (m3) does not, so tell the model how lumpy the week is
    di = p.get("date_index") or []
    if len(di) == len(cost) and len(cost) >= 28 and c28 > 0:
        try:
            wd = [datetime.strptime(d, "%Y-%m-%d").weekday() for d in di[-28:]]
            we = sum(v for v, w in zip(cost[-28:], wd) if w >= 5) / c28
            f["cost_weekend_share"] = we
        except ValueError:
            pass

    agg = pw.get("account_aggregates") or {}
    for k, v in agg.items():
        x = num(v)
        f["agg_" + k] = math.log1p(x) if (k.endswith("micros") and x == x and x >= 0) else x
    f["agg_avg_roas"] = (sum(val) / sum(cost)) if cost and sum(cost) > 0 else NAN
    acct_spend = num(agg.get("avg_daily_spend_micros")) / 1e6
    if acct_spend == acct_spend and acct_spend > 0 and cost:
        f["camp_share_of_acct"] = _mean(cost[-28:]) / acct_spend
    f["acct_conv_daily"] = num(agg.get("avg_daily_conversions"))

    # ---- timing ---------------------------------------------------------------
    em = p.get("episode_metadata") or {}
    ab = p.get("action_bundle") or {}
    we_s = em.get("action_window_end") or ab.get("window_end")
    ws_s = em.get("action_window_start") or ab.get("window_start")
    try:
        we_ = datetime.fromisoformat(we_s)
        ws_ = datetime.fromisoformat(ws_s)
        f["t_dow"], f["t_hour"], f["t_dom"], f["t_month"] = we_.weekday(), we_.hour, we_.day, we_.month
        f["t_win_hours"] = (we_ - ws_).total_seconds() / 3600.0
        f["t_doy"] = we_.timetuple().tm_yday
        if di:
            f["t_gap_days"] = (we_.date() - datetime.strptime(di[-1], "%Y-%m-%d").date()).days
    except (TypeError, ValueError):
        pass
    for k, v in (em.get("environmental_context") or {}).items():
        f["env_" + k] = num(v)
    f["c_resolution"] = str(em.get("measurement_resolution"))
    f["c_coverage_status"] = str(em.get("coverage_status"))

    # ---- account --------------------------------------------------------------
    st = p.get("account_state") or {}
    for k in ("account_type", "currency_code", "signal_class", "spend_bucket", "tracking_reliability"):
        f["c_" + k] = str(st.get(k))
    gb = st.get("goal_basis") or {}
    f["c_goal_basis"] = str(gb.get("basis"))
    f["c_goal_source"] = str(gb.get("source"))
    f["goal_guarded"] = num(gb.get("guarded"))
    h = st.get("health") or {}
    for k in ("checks_run", "compliance_score", "issues_count"):
        f["health_" + k] = num(h.get(k))
    f["c_compliance_trend"] = str(h.get("compliance_trend"))
    pc = st.get("portfolio_context") or {}
    f["pf_campaigns"] = num(pc.get("active_campaign_count"))
    x = num(pc.get("total_monthly_spend_micros"))
    f["pf_spend"] = math.log1p(x) if x == x and x >= 0 else NAN
    arch = st.get("archetypes") or []
    f["arch_n"] = len(arch)
    f["arch_maxsev"] = max([num(a.get("severity_score")) for a in arch if num(a.get("severity_score")) == num(a.get("severity_score"))] or [0.0])
    dp = p.get("diagnostic_position") or {}
    for a in (dp.get("active") or []):
        k = "ar_" + str(a.get("archetype_id"))
        f[k] = f.get(k, 0.0) + 1.0
    ro = dp.get("rollup") or {}
    f["dp_active"], f["dp_blocking"], f["dp_mod"] = num(ro.get("active_count")), num(ro.get("blocking_count")), num(ro.get("modulator_count"))
    f["c_dp_cluster"] = str(ro.get("cluster"))
    prof = p.get("account_profile") or {}
    vel = prof.get("velocity") or {}
    f["vel_count"], f["vel_per_day"] = num(vel.get("change_count")), num(vel.get("changes_per_active_day"))
    f["c_vel_band"] = str(vel.get("velocity_band"))
    ver = prof.get("vertical") or {}
    f["c_vertical"] = str(ver.get("top_level"))
    f["c_industry"] = str(ver.get("anchor_industry_path"))
    cm = p.get("campaign_metadata") or []
    if cm:
        f["c_camp_status"] = str(cm[0].get("status"))

    # ---- the change -----------------------------------------------------------
    bs = ab.get("bundle_summary") or {}
    for k in ("action_count", "has_destructive", "has_improvement", "max_risk_score",
              "net_capacity_delta", "net_efficiency_delta", "weighted_impact_ratio"):
        f["bs_" + k] = num(bs.get(k))
    f["c_bs_tier"] = str(bs.get("max_blast_radius_tier"))
    sm = bs.get("source_mix") or {}
    tot = sum(v for v in sm.values() if isinstance(v, (int, float))) or 0
    f["src_system_share"] = (sm.get("system", 0) or 0) / tot if tot else NAN
    cd = bs.get("change_descriptor") or {}
    f["cd_described"] = num(cd.get("described_share"))
    for grp in ("by_match_type", "by_brand_context"):
        for k, v in (cd.get(grp) or {}).items():
            f["cd_%s_%s" % (grp[3:], k)] = num(v)
    acts = ab.get("actions") or []
    f["n_actions"] = len(acts)
    bud_prev = bud_new = 0.0
    neg_cost_share = NAN
    for i, a in enumerate(acts):
        if composite:
            if i == 0:
                d = a.get("descriptor") or {}
                br = a.get("blast_radius") or {}
                for k in ("conversion_contribution", "entity_count", "impact_ratio",
                          "impression_contribution", "sibling_campaign_count", "spend_contribution"):
                    f["br_" + k] = num(br.get(k))
                f["c_first_source"] = str(a.get("source"))
            continue
        if i < 400:
            k = "at_" + str(a.get("type")).replace("SHARED_", "")
            f[k] = f.get(k, 0.0) + 1.0
        m = a.get("magnitude") or {}
        if m.get("previous_amount_micros") is not None and m.get("new_amount_micros") is not None:
            bud_prev += float(m["previous_amount_micros"]) / 1e6
            bud_new += float(m["new_amount_micros"]) / 1e6
        if m.get("change_type") == "target_value" or m.get("new_target") is not None:
            f["tgt_change_pct"] = num(m.get("target_change_pct"))
            f["tgt_vs_current_pct"] = num(m.get("target_vs_current_pct"))
            f["c_tgt_metric"] = str(m.get("metric"))
        d = a.get("descriptor") or {}
        fp = d.get("footprint") or {}
        if fp:
            x = band(fp.get("cost_share") if "cost_share" in fp else fp.get("cost"))
            if x == x:
                neg_cost_share = max(neg_cost_share, x) if neg_cost_share == neg_cost_share else x
        if i == 0:
            br = a.get("blast_radius") or {}
            for k in ("conversion_contribution", "entity_count", "impact_ratio",
                      "impression_contribution", "sibling_campaign_count", "spend_contribution"):
                f["br_" + k] = num(br.get(k))
            f["c_first_type"] = str(a.get("type")).replace("SHARED_", "")
            f["c_first_source"] = str(a.get("source"))
            f["c_first_risk"] = str(a.get("risk_tier"))
            f["c_first_impact"] = str(a.get("impact_class"))
            f["c_desc_kind"] = str(d.get("kind"))
            f["c_desc_brand"] = str(d.get("brand_context"))
            f["c_desc_match"] = str(d.get("match_type"))
            f["c_desc_edit"] = str(d.get("edit_kind"))
            f["c_desc_status_to"] = str(d.get("status_to"))
    f["neg_footprint_cost"] = neg_cost_share
    if bud_prev > 0 and bud_new > 0:
        f["bud_lr"] = math.log(bud_new / bud_prev)
        f["bud_new"] = math.log1p(bud_new)
        if cost:
            m7, m28 = _mean(cost[-7:]), _mean(cost[-28:])
            f["bud_util7_prev"] = m7 / bud_prev          # was the old budget binding?
            f["bud_util28_prev"] = m28 / bud_prev
            f["bud_util7_new"] = m7 / bud_new
            f["bud_max_prev"] = max(cost[-14:]) / bud_prev
            if m28 > 0:
                # cost if spend simply follows the budget, as a delta vs the 28d baseline
                f["bud_implied_d"] = min(m7, bud_new) / m28 - 1.0 if bud_new < bud_prev else (m7 * min(bud_new / bud_prev, 3.0)) / m28 - 1.0

    # ---- change context -------------------------------------------------------
    cc = ab.get("change_context") or {}
    f["c_cc_coverage"] = str(cc.get("coverage"))
    f["cc_touched_ag"] = band(cc.get("touched_ad_groups_band"))
    f["cc_camp_ag"] = band(cc.get("campaign_ad_groups_band"))
    tag = cc.get("touched_ad_group") or {}
    for k in ("conversion_share_of_campaign", "cost_share_of_campaign", "impression_share_of_campaign", "keywords_band"):
        f["tag_" + k] = band(tag.get(k))
    f["c_tag_status"] = str(tag.get("status")) if tag else "none"
    for k in ("weekly_cost_index", "weekly_clicks_index", "weekly_conversions_index"):
        w = [x for x in (tag.get(k) or []) if isinstance(x, (int, float))]
        if w:
            f["tag_%s_last" % k[7:11]] = w[-1]
            f["tag_%s_n" % k[7:11]] = len(w)
    acc = cc.get("account") or {}
    f["acc_campaigns"] = band(acc.get("campaigns_band"))
    for c in (acc.get("campaigns") or []):
        if c.get("touched"):
            f["acc_t_cost_share"] = band(c.get("cost_share"))
            f["acc_t_conv_share"] = band(c.get("conversion_share"))
            f["acc_t_kw"] = band(c.get("keywords_band"))
            w = [x for x in (c.get("weekly_cost_index") or []) if isinstance(x, (int, float))]
            if w:
                f["acc_t_w_last"] = w[-1]
                f["acc_t_w_last2"] = _mean(w[-2:])
                f["acc_t_w_first"] = _mean(w[:4])
            break
    f["sib_n"] = len(cc.get("siblings") or [])
    hist = cc.get("history") or {}
    ha = hist.get("account") or {}
    f["h_acc30"], f["h_acc90"] = band(ha.get("changes_30d")), band(ha.get("changes_90d"))
    for k, v in (ha.get("by_source") or {}).items():
        f["h_src_" + k] = band(v)
    f["h_camp90"] = band(hist.get("campaign_changes_90d"))
    hc = hist.get("campaign") or {}
    mind = NAN
    for fam, d in hc.items():
        if isinstance(d, dict):
            f["h_%s_30" % fam] = band(d.get("changes_30d"))
            x = band(d.get("days_since_last"))
            f["h_%s_since" % fam] = x
            if x == x:
                mind = min(mind, x) if mind == mind else x
    f["h_min_since"] = mind
    f["h_concurrent"] = sum(band(v) for v in (hist.get("concurrent") or {}).values() if band(v) == band(v))
    po = hist.get("prior_outcomes") or []
    f["po_n"] = len(po)
    for key in ("cost", "conversions", "efficiency"):
        xs = [_OUT_BAND[o.get(key)] for o in po if o.get(key) in _OUT_BAND]
        if xs:
            f["po_%s_first" % key] = xs[0]
            f["po_%s_mean" % key] = _mean(xs)
    sea = cc.get("seasonality") or {}
    f["c_camp_age"] = str(sea.get("campaign_age"))
    f["sea_months"] = num(sea.get("months_with_data"))
    f["sea_week"] = num(sea.get("week_of_year"))
    for key in ("cost_index_12m", "conversions_index_12m"):
        idx = sea.get(key) or []
        if len(idx) == 12:
            k = key[:4]
            last = idx[-1] if isinstance(idx[-1], (int, float)) else NAN
            f["sea_%s_last" % k] = last
            f["sea_%s_same_ly" % k] = num(idx[0])
            f["sea_%s_next_ly" % k] = num(idx[1])
            if isinstance(idx[0], (int, float)) and isinstance(idx[1], (int, float)) and idx[0] > 0:
                f["sea_%s_ly_step" % k] = idx[1] / idx[0] - 1.0
    coh = cc.get("cohort") or {}
    for k in ("conversion_rate", "cpa", "ctr", "cohort_size", "cohort_depth"):
        f["coh_" + k] = band(coh.get(k))
    geo = cc.get("geo") or {}
    f["_acct"] = str(st.get("customer_id_hash"))
    f["_camp"] = "|".join(sorted(camps.keys()))
    f["_m7"], f["_m28"] = (_mean(cost[-7:]), _mean(cost[-28:])) if cost else (0.0, 0.0)
    f["_k28"] = k28
    spend_days = [v for v, c_ in zip(conv, cost) if c_ > 0]
    f["_b60c"] = _mean(spend_days) if spend_days else 0.0
    f["_bud_lr"] = f.get("bud_lr", 0.0)
    f["c_geo_area"] = str(geo.get("area_type"))
    f["c_geo_dep"] = str(geo.get("location_dependence") or geo.get("dependence"))
    return f


def basket_features(fs):
    """Features of the other episodes of the same account in the same daily basket.
    The container sees a whole basket at once, so this is available live. In place."""
    by = {}
    for f in fs:
        by.setdefault(f.get("_acct"), []).append(f)
    for acct, g in by.items():
        camps = {}
        for f in g:
            camps.setdefault(f.get("_camp"), f)
        m7 = sum(c["_m7"] for c in camps.values())
        m28 = sum(c["_m28"] for c in camps.values())
        fam = {}
        for f in g:
            fam[f.get("c_tk_family")] = fam.get(f.get("c_tk_family"), 0) + 1
        ncamp_ep = {}
        for f in g:
            ncamp_ep[f.get("_camp")] = ncamp_ep.get(f.get("_camp"), 0) + 1
        bud = sum(c.get("_bud_lr", 0.0) for c in camps.values())
        for f in g:
            f["bk_acct_eps"] = float(len(g))
            f["bk_acct_camps"] = float(len(camps))
            f["bk_camp_eps"] = float(ncamp_ep[f.get("_camp")])
            f["bk_acct_fams"] = float(len(fam))
            f["bk_same_fam"] = float(fam[f.get("c_tk_family")])
            f["bk_pauses"] = float(fam.get("CAMPAIGN_PAUSE", 0))
            f["bk_budgets"] = float(fam.get("BUDGET", 0))
            f["bk_bud_lr_sum"] = bud
            f["bk_acct_r7"] = math.log((m7 + 0.02 * m28 + 1e-9) / (m28 + 0.02 * m28 + 1e-9)) if (m7 > 0 or m28 > 0) else NAN
            f["bk_camp_share"] = f["_m28"] / m28 if m28 > 0 else NAN
            f["bk_acct_k28"] = sum(c["_k28"] for c in camps.values())
    return fs
