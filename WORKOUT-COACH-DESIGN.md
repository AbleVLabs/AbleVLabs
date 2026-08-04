# Workout Coach — design note

*Parked until the scheduling app is done. Written down so it isn't lost.*

---

## What it is

A program builder for people who want to train and have no idea where to start.
It answers three questions and explains every answer:

1. **Which exercises?** — given your body, your equipment, and anything that hurts.
2. **In what order?** — within a session, and why that order and not another.
3. **On which days?** — how the week fits together around your actual life.

It does **not** hand you a spreadsheet of percentages. No 1RM testing, no
"4×8 @ 72.5%", no RPE tables. Those are the right tools for someone two years
in and completely wrong for someone who has never touched a barbell.

## Who it's for

Anyone, but built for the person standing in a gym doorway who doesn't want to
look stupid. That single sentence should settle most design arguments.

## The one thing that decides whether this works

**For a beginner, adherence beats optimality by a mile.** A theoretically
perfect program done for three weeks loses to a mediocre one done for two
years, and it isn't close. The literature on training outcomes is dominated by
consistency, not programme design.

So this optimises for *"will they come back on Thursday"*, which changes
decisions in ways that look wrong to an experienced lifter:

- **Sessions stay short.** 45 minutes beats 90 if 90 means skipping.
- **Early sessions deliberately undershoot.** Crippling soreness in week one is
  the single best predictor of quitting. Leaving someone feeling capable is
  worth more than the stimulus you gave up.
- **Machines are not a compromise.** For a beginner they have a lower skill
  floor, lower injury risk, and let you push closer to failure safely. Free
  weights can come later, or never. Hypertrophy outcomes between machines and
  free weights are broadly comparable — the "free weights are superior" belief
  is largely cultural.
- **Enjoyment is a programming variable.** If someone hates lunges, the plan
  should route around them. There is always another way to load that muscle,
  and the one they'll actually do wins.

## Why explaining matters more than prescribing

Most apps hand you a plan. You follow it without understanding it, and when
life breaks the plan — travel, a busy week, a gym with different machines —
you have no idea how to adapt, so you stop.

The goal here is a user who eventually doesn't need the app. Every choice comes
with its reason, in plain language:

> **Leg press before squats today.** Your back is the limiting factor, so we
> pre-tire the quads on a machine that keeps your spine supported. You'll need
> noticeably less weight on the bar to work just as hard — same stimulus for
> the legs, far less load through the spine.

That's the product. The plan is the delivery mechanism.

---

## The science, rated honestly

Some of this is settled and some of it is fashionable. Saying which is which
is the whole point of building it this way.

### Strong evidence

**Full range of motion, with emphasis on the lengthened position.**
Training through a full ROM produces more hypertrophy than partials, and the
stretched portion appears to be where most of that advantage lives. Partials
performed *at long muscle lengths* can even rival full ROM — partials at short
lengths do not. This is one of the more robust recent findings and it should
shape exercise selection throughout: prefer movements that load the muscle
while it's long (Romanian deadlifts over back extensions, overhead extensions
over pushdowns, deep lunges over short-range presses).

**Two sessions per muscle per week beats one, at matched weekly volume.**
Well supported. It also happens to suit beginners for a separate reason:
practising a movement twice a week builds skill faster.

**Proximity to failure drives the stimulus.** Sets taken close to failure grow
muscle; sets stopped far from it mostly don't. Beginners chronically stop too
early because they don't yet know what hard feels like — which is a *coaching*
problem, not a programming one, and the app should treat it that way.

**Progressive overload is the mechanism.** More reps, more weight, better
control, more sets — any of them, over time.

### Mixed or overstated

**Pre-exhaustion for extra hypertrophy — weak.** The evidence that
pre-exhausting a muscle makes it grow *more* is unconvincing; it mostly just
reduces performance on the compound that follows.

**But pre-exhaustion as load management — mechanically sound**, and that's
exactly how it's used here. If the quads are already tired, a given effort on
the squat needs less absolute weight on the bar, which means less spinal
compression for the same leg stimulus. That's a real and defensible reason to
invert the usual order. Worth being precise about *why* we're doing it, since
the popular justification is the one that doesn't hold up.

**"Compounds first, always" — a default, not a law.** Sensible when the
compound is the priority. Wrong when the goal is sparing a joint, when the
compound isn't the point, or when the person can't yet do it well.

**Muscle confusion, exotic exercise variety, "shocking" the muscle** — no.
Variety helps adherence and joint comfort. It does not have a separate
hypertrophic magic.

**Soreness as a measure of a good session** — no. Soreness tracks novelty and
eccentric damage, not growth. Worth saying explicitly, because beginners judge
sessions by it and then chase it.

### Where the tool should shut up

Anything requiring a diagnosis. See the safety section.

---

## Exercise order — the actual logic

Ordering isn't arbitrary and it isn't "big to small." It's a priority stack:

1. **Whatever matters most goes first**, while you're fresh — highest skill
   demand, or the goal of the session.
2. **Unless a joint needs protecting**, in which case pre-tire the target on
   something supportive first so the loaded movement needs less weight.
3. **Then the rest**, heaviest and most technical before lightest.
4. **Antagonist pairs** (push/pull) can share rest periods without hurting
   performance — the single best way to fit a session into 45 minutes.
5. **Nothing that pre-fatigues a stabiliser** you'll need later. Grip work
   before rows, lower back before squats — bad order, common mistake.

## Weekly placement — the actual logic

1. **48 hours before hammering the same muscle hard again.**
2. **Priority work lands where you're freshest** — first session after a rest
   day, not Friday night.
3. **Don't stack two heavy lower-body days back to back.** Lower body eats more
   systemic recovery than people expect.
4. **The week must survive contact with reality.** A four-day plan that assumes
   perfect attendance fails on week two. Build a three-day core that works
   alone, and treat the fourth as a bonus rather than a dependency.
5. **Frequency follows availability, not the other way round.** Two days a week
   is a real training plan. Plenty of programmes tell people it isn't, and
   those people stop.

---

## Safety posture

This is health advice, and that raises the bar. A wrong feature-importance
ranking wastes an afternoon; a programme that ramps volume too fast injures
someone.

**It does not diagnose.** "My back hurts" is not an input the tool can
interpret. It can offer lower-spinal-load alternatives; it cannot tell you what
is wrong or whether training through it is safe. That distinction must be
explicit in the interface, not buried in a disclaimer.

**Hard ceilings, regardless of what the logic suggests.** Caps on weekly volume
increases, mandatory easier weeks, a floor on session spacing. The generator
must not be able to talk itself past these.

**Absolute contraindications route to a human.** Chest pain, numbness, loss of
strength in a limb, pain that wakes you at night, recent surgery. These stop the
flow and say see someone — not "here's a modification."

**"I don't know" is a valid output.** If the constraints can't produce a
sensible plan — one day a week, no equipment, three injuries — it should say so
rather than generate something that technically satisfies the inputs. Same
instinct as kami refusing to rank raw coefficients.

---

## Open questions

- **Name.** Nothing yet. Follows the AbleVLabs pattern of short mythic names.
- **Delivery.** Web app, or a Python library with a web front end like the
  others? A library is more consistent with the portfolio; an app is more
  usable by the actual target user, who does not pip install anything.
- **Does it track, or just prescribe?** Tracking makes it adaptive and much more
  useful. It also makes it an app someone has to keep using, and a much bigger
  build.
- **How does agoge fit?** Possibly not yet. Its RIR estimation is exactly the
  numeric detail this user doesn't want to see. It might sit underneath later,
  invisibly, translating "that felt hard" into a progression decision — which
  would be a much better use of it than exposing the model directly.
- **Exercise database.** The unglamorous core of the whole thing: every movement
  tagged by muscle, equipment, skill floor, spinal load, joint stress, ROM
  characteristics and substitutions. This is where the real work is, and it has
  to be built by hand.

---

## Why this belongs in the portfolio

Everything here explains itself. kami teaches machine learning while doing
machine learning. Paranoid Penguin explains security findings and states which
domains it cannot assess. This teaches training while programming it — and
tells you when it doesn't know.

That's a coherent point of view across four projects, and it's rarer than it
sounds.
