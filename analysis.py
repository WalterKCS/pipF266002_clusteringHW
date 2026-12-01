"""Gym member k-means: fit on 70%, check on 30%, decide who gets the $10 credit."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

RANDOM_STATE = 42
K_RANGE = range(1, 9)

# member_id identifies a row. It does not describe the member or how they use the gym.
FEATURES = [
    "age",
    "visits_per_month",
    "avg_visit_minutes",
    "classes_per_month",
    "months_member",
    "monthly_extras_spend",
]

# Credit costs $10. A member already spending $20+ buys the same extras without it (net -$10).
# A member under $20 spends $25 more; at a 60% margin that is $15, so the credit nets +$5.
CREDIT_COST = 10.0
GIVEAWAY_SPEND = 20.0
STIMULATED_NET = 5.0


def squared_distances(X, centers):
    """Label each row by its nearest center and return the sum of squared distances."""
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    return labels, float(d2.min(axis=1).sum())


def elbow_k(sse):
    """k farthest above the straight line from the first SSE to the last."""
    ks = np.arange(1, len(sse) + 1, dtype=float)
    y = np.asarray(sse, dtype=float)
    line = y[0] + (y[-1] - y[0]) * (ks - ks[0]) / (ks[-1] - ks[0])
    return int(ks[np.argmax(line - y)])


def member_net(extras_spend, gets_credit):
    if not gets_credit:
        return 0.0
    if extras_spend >= GIVEAWAY_SPEND:
        return -CREDIT_COST
    return STIMULATED_NET


def segment_name(center):
    """Name a group from its center (the average member), in original units."""
    if center["classes_per_month"] >= 5 and center["monthly_extras_spend"] >= 30:
        return "class spenders"
    if center["visits_per_month"] >= 12 and center["classes_per_month"] < 2:
        return "solo regulars"
    if center["months_member"] >= 40:
        return "long-time members"
    return "new casuals"


def main():
    df = pd.read_csv("gym_members.csv")
    train, test = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURES])
    X_test = scaler.transform(test[FEATURES])

    models = {}
    train_sse = []
    test_sse = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        km.fit(X_train)
        models[k] = km
        train_sse.append(km.inertia_)
        # Test spread uses the training centers only. The model is not refit.
        _, sse = squared_distances(X_test, km.cluster_centers_)
        test_sse.append(sse)

    chosen_k = elbow_k(train_sse)
    test_elbow = elbow_k(test_sse)
    chosen = models[chosen_k]

    def assign(frame):
        labels, _ = squared_distances(
            scaler.transform(frame[FEATURES]), chosen.cluster_centers_
        )
        return labels

    all_members = pd.concat([train, test], ignore_index=True)
    all_members["segment_id"] = np.concatenate([chosen.labels_, assign(test)])

    centers = pd.DataFrame(
        scaler.inverse_transform(chosen.cluster_centers_), columns=FEATURES
    )
    centers["segment_id"] = np.arange(chosen_k)
    centers["name"] = centers.apply(segment_name, axis=1)
    centers["n_members"] = (
        all_members["segment_id"].value_counts().sort_index().to_numpy()
    )
    names = dict(zip(centers["segment_id"], centers["name"]))

    # A segment gets the credit only when member-by-member nets sum to a gain.
    # The long-time members average under $20, but enough of them already spend
    # $20+ that crediting the whole segment loses money.
    credit_ids = set()
    print(f"rows={len(df)}  train={len(train)}  test={len(test)}")
    print("features:", ", ".join(FEATURES))
    print("left out: member_id")
    print("scaling: standard scaler, fit on the training members only")
    print()
    print("k   train SSE    test SSE")
    for k, tr, te in zip(K_RANGE, train_sse, test_sse):
        mark = "  <-- chosen" if k == chosen_k else ""
        print(f"{k}  {tr:10.1f}  {te:10.1f}{mark}")
    print()
    print(f"training elbow k={chosen_k}; test elbow k={test_elbow}")
    print(f"test SSE at k=1 (baseline): {test_sse[0]:.1f}")
    print(f"test SSE at k={chosen_k} (v1):      {test_sse[chosen_k - 1]:.1f}")
    print()

    print("segment centers (average member) and credit decision")
    for _, c in centers.iterrows():
        sid = int(c["segment_id"])
        spend = all_members.loc[
            all_members["segment_id"] == sid, "monthly_extras_spend"
        ]
        net = sum(member_net(s, True) for s in spend)
        gets = net > 0
        if gets:
            credit_ids.add(sid)
        print(
            f"  {sid} {c['name']}: n={int(c['n_members'])}, "
            f"age {c['age']:.0f}, {c['visits_per_month']:.0f} visits, "
            f"{c['avg_visit_minutes']:.0f} min, {c['classes_per_month']:.1f} classes, "
            f"{c['months_member']:.0f} months, extras ${c['monthly_extras_spend']:.0f}"
        )
        print(
            f"     if credited: {(spend < GIVEAWAY_SPEND).sum()} members net +$5, "
            f"{(spend >= GIVEAWAY_SPEND).sum()} members net -$10, "
            f"segment net ${net:.0f} -> credit={'yes' if gets else 'no'}"
        )

    def offer(member):
        """Return the segment name and whether this member gets the $10 credit."""
        row = pd.DataFrame([{col: member[col] for col in FEATURES}])
        seg = int(assign(row)[0])
        return names[seg], seg in credit_ids

    new_member = {
        "age": 30,
        "visits_per_month": 4,
        "avg_visit_minutes": 42,
        "classes_per_month": 1,
        "months_member": 5,
        "monthly_extras_spend": 10,
    }
    new_name, new_credit = offer(new_member)
    print()
    print(f"new member -> {new_name}, credit={'yes' if new_credit else 'no'}")

    baseline_net = sum(member_net(s, True) for s in all_members["monthly_extras_spend"])
    v1_net = sum(
        member_net(s, sid in credit_ids)
        for s, sid in zip(all_members["monthly_extras_spend"], all_members["segment_id"])
    )
    print(f"baseline monthly net (credit to everyone): ${baseline_net:.0f}")
    print(f"v1 monthly net (credit to new casuals only): ${v1_net:.0f}")
    print(f"v1 minus baseline: ${v1_net - baseline_net:.0f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(list(K_RANGE), train_sse, "o-", label="training")
    ax.plot(list(K_RANGE), test_sse, "s-", label="test")
    ax.axvline(chosen_k, color="gray", linestyle="--", label=f"k={chosen_k}")
    ax.set_xlabel("k (number of groups)")
    ax.set_ylabel("within-group sum of squared distances")
    ax.set_xticks(list(K_RANGE))
    ax.legend()
    fig.tight_layout()
    fig.savefig("elbow.png", dpi=150)


if __name__ == "__main__":
    main()
