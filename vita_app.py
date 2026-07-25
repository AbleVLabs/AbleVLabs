"""
VITA — Streamlit app

A mobile-friendly front end for the VITA training engine: calibrate a lift from
your all-out sets, log sets live and get coaching feedback, and build a plan.

Run locally:   streamlit run vita_app.py
Deploy free:   push this file + requirements.txt + the vita/ package folder to a
               repo, then point Streamlit Community Cloud at it.
"""

import os
import sys
import warnings

import pandas as pd
import streamlit as st

# Make the VITA engine importable whether it lives inside the AbleVLabs monorepo
# (ablevlabs/vita/) or is vendored as a vita/ folder next to this file. We add the
# likely locations to the path and import `vita` directly — this avoids pulling in
# the rest of the ablevlabs package (lana, kami) and their dependencies.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.join(_HERE, "ablevlabs"), _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import vita  # noqa: E402

st.set_page_config(page_title="VITA", page_icon="🏋️", layout="centered")

# --------------------------------------------------------------------------
# session state
# --------------------------------------------------------------------------
st.session_state.setdefault("lifts", {})  # name -> vita.Lift
st.session_state.setdefault("workout", None)  # active vita.Workout
st.session_state.setdefault("active_lift", None)  # name of the lift being trained
st.session_state.setdefault("log", [])  # rows for the session table
st.session_state.setdefault("last_readout", None)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def zone_box(status: str, advice: str, zone: str) -> None:
    """Show a set's coaching line, colored by how close to failure it is."""
    line = f"**{status}** — {advice}"
    if zone in ("failure", "past failure"):
        st.error(line)
    elif zone == "maximal":
        st.warning(line)
    elif zone == "warm-up":
        st.info(line)
    else:
        st.success(line)


def capacity_bar(workout) -> None:
    cap = max(0.0, min(1.0, workout.capacity))
    st.progress(cap, text=f"Capacity: {cap * 100:.0f}%")


# --------------------------------------------------------------------------
# header
# --------------------------------------------------------------------------
st.title("🏋️ VITA")
st.caption("Vivanco Intelligent Training Assistant — know your reps in reserve.")

tab_cal, tab_train, tab_plan = st.tabs(["Calibrate", "Train", "Plan"])


# --------------------------------------------------------------------------
# Calibrate
# --------------------------------------------------------------------------
with tab_cal:
    st.subheader("Calibrate a lift")
    st.write(
        "Enter two or more all-out sets (taken to failure or close) at "
        "**different loads**. More sets, and a wider spread of loads, give a "
        "more confident curve."
    )

    name = st.text_input("Lift name", value="Bench Press", key="cal_name")
    seed = pd.DataFrame({"weight": [315.0, 275.0], "reps": [5, 9]})
    edited = st.data_editor(
        seed,
        num_rows="dynamic",
        key="cal_sets",
        column_config={
            "weight": st.column_config.NumberColumn(
                "Weight (lb)", min_value=0.0, step=5.0
            ),
            "reps": st.column_config.NumberColumn("Reps", min_value=1, step=1),
        },
    )

    if st.button("Calibrate", type="primary", key="cal_go"):
        rows = [
            (float(r.weight), float(r.reps))
            for r in edited.itertuples()
            if pd.notna(r.weight) and pd.notna(r.reps) and r.weight > 0 and r.reps > 0
        ]
        if len(rows) < 2:
            st.error("Enter at least two valid sets.")
        else:
            try:
                builder = vita.Calibration(name or "Lift")
                for w, reps in rows:
                    builder.add_set(w, reps)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    lift = builder.fit(
                        strict=False
                    )  # forgiving: flag outliers, don't crash
                st.session_state.lifts[name or "Lift"] = lift

                st.success(f"Calibrated **{name}** — 1RM ≈ {lift.one_rep_max:.0f} lb")
                c1, c2 = st.columns(2)
                c1.metric("Estimated 1RM", f"{lift.one_rep_max:.0f} lb")
                c2.metric(
                    "Confidence",
                    (lift.confidence or "—").title(),
                    help="How well your sets pin down the curve.",
                )
                for m in lift.report.messages:
                    st.caption("• " + m)
                for warn in caught:
                    st.warning(str(warn.message))
            except ValueError as e:
                st.error(str(e))

    if st.session_state.lifts:
        st.caption("Calibrated: " + ", ".join(st.session_state.lifts))


# --------------------------------------------------------------------------
# Train
# --------------------------------------------------------------------------
with tab_train:
    st.subheader("Train")
    if not st.session_state.lifts:
        st.info("Calibrate a lift first (Calibrate tab).")
    else:
        names = list(st.session_state.lifts)
        choice = st.selectbox("Lift", names, key="train_lift")

        if st.button("Start / reset session", key="start_sess"):
            st.session_state.workout = vita.Workout(st.session_state.lifts[choice])
            st.session_state.active_lift = choice
            st.session_state.log = []
            st.session_state.last_readout = None

        w = st.session_state.workout
        if w is None or st.session_state.active_lift != choice:
            st.caption("Press **Start / reset session** to begin logging this lift.")
        else:
            capacity_bar(w)

            with st.form("log_form", clear_on_submit=True):
                f1, f2 = st.columns(2)
                weight = f1.number_input(
                    "Weight (lb)", min_value=0.0, step=5.0, value=275.0
                )
                reps = f2.number_input("Reps", min_value=0, step=1, value=8)
                submitted = st.form_submit_button("Log set", type="primary")

            if submitted:
                ls = w.log_set(weight=weight, reps=reps)
                st.session_state.log.append(
                    {
                        "Set": ls.number,
                        "Weight": weight,
                        "Reps": int(reps),
                        "RIR": round(ls.rir, 1),
                        "RPE": ls.rpe,
                        "Status": ls.status,
                    }
                )
                st.session_state.last_readout = {
                    "rir": ls.rir,
                    "rpe": ls.rpe,
                    "cap": w.capacity,
                    "status": ls.status,
                    "advice": ls.advice,
                    "zone": ls.coaching.zone,
                }

            lr = st.session_state.last_readout
            if lr:
                m1, m2, m3 = st.columns(3)
                m1.metric("RIR", f"{lr['rir']:.1f}")
                m2.metric("RPE", f"{lr['rpe']:g}")
                m3.metric("Capacity now", f"{lr['cap'] * 100:.0f}%")
                zone_box(lr["status"], lr["advice"], lr["zone"])

            if st.session_state.log:
                st.divider()
                st.write("**This session**")
                st.dataframe(pd.DataFrame(st.session_state.log), hide_index=True)
                last = w.last_recommendation
                if last:
                    st.caption("Coach: " + last)


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------
with tab_plan:
    st.subheader("Build a plan")
    if not st.session_state.lifts:
        st.info("Calibrate a lift first (Calibrate tab).")
    else:
        names = list(st.session_state.lifts)
        choice = st.selectbox("Lift", names, key="plan_lift")
        lift = st.session_state.lifts[choice]

        mode = st.radio(
            "Mode",
            ["rir", "fixed", "topset"],
            horizontal=True,
            key="plan_mode",
            help="rir: hold a target RIR · fixed: hold the reps · topset: top set + back-offs",
        )

        c1, c2 = st.columns(2)
        weight = c1.number_input(
            "Weight (lb)",
            min_value=0.0,
            step=5.0,
            value=float(round(lift.one_rep_max * 0.8)),
            key="plan_weight",
        )
        sets = c2.number_input(
            "Sets", min_value=1, max_value=12, step=1, value=5, key="plan_sets"
        )

        target_rir, reps, backoff = 2, None, 10.0
        if mode in ("rir", "topset"):
            target_rir = st.slider("Target RIR", 0, 5, 2, key="plan_rir")
        if mode == "fixed":
            reps = st.number_input(
                "Reps per set", min_value=1, step=1, value=8, key="plan_reps"
            )
        if mode == "topset":
            backoff = st.slider("Back-off %", 5, 25, 10, key="plan_backoff")

        if st.button("Build plan", type="primary", key="plan_go"):
            try:
                tw = vita.Workout(lift)  # fresh session at full capacity
                plan = tw.build_plan(
                    weight=weight,
                    sets=int(sets),
                    mode=mode,
                    target_rir=target_rir,
                    reps=(int(reps) if reps else None),
                    backoff_pct=backoff,
                )
                st.caption(plan.header)
                df = plan.to_frame()
                df["rir"] = df["rir"].round(1)
                st.dataframe(df, hide_index=True)
            except ValueError as e:
                st.error(str(e))


st.divider()
st.caption("Powered by the VITA engine · the Vivanco Proximity-to-Failure Model")
