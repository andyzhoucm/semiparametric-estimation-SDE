import numpy as np


def fold_plan(data, rc):
    sources = rc["source_folds"]
    if len(sources) != 2 or sorted(k for item in sources for k in item) != sorted(
        data.fold.unique()
    ):
        raise ValueError("Source folds must form an exact two-fold partition")
    twofold = np.empty(len(data), dtype=int)
    parts = []
    for k, source in enumerate(sources):
        held = data.fold.isin(source).to_numpy()
        valid = np.zeros(len(data), dtype=bool)
        train = ~held
        purge_s = rc["validation_purge_seconds"]
        validation_days = {}
        eligible_names = sorted(data.loc[~held, "trajectory"].unique())
        for j, (name, rows) in enumerate(data[~held].groupby("trajectory", sort=True)):
            if (
                rc.get("validation_mode") == "one_whole_day"
                and name != eligible_names[0]
            ):
                continue
            offset = (
                0
                if rc.get("validation_mode") == "one_whole_day"
                else rc["validation_day_offsets"][j % len(rc["validation_day_offsets"])]
            )
            day = (
                int(name[1:]) - 1 + offset
            )  # Natural trajectory IDs are d<starting day of year>.
            begin, end = day * 86400, (day + 1) * 86400
            valid[rows.index] = rows.start_s.ge(begin) & rows.end_s.le(end)
            excluded = data.index[
                ~held & data.start_s.lt(end + purge_s) & data.end_s.gt(begin - purge_s)
            ]
            train[excluded] = False
            validation_days[name] = day + 1
        if not valid.any() or (held & valid).any() or (valid & train).any():
            raise ValueError(
                "Invalid separation between fitting, validation and held scores"
            )
        twofold[held] = k
        indices = [np.flatnonzero(mask) for mask in (train, valid, held)]
        parts.append(
            (
                dict(
                    fold=k,
                    training=list(data.loc[train, "trajectory"].unique()),
                    validation_days_by_trajectory=validation_days,
                    held=list(data.loc[held, "trajectory"].unique()),
                    training_rows=int(train.sum()),
                    validation_rows=int(valid.sum()),
                    purged_rows=int((~held & ~valid & ~train).sum()),
                    held_rows=int(held.sum()),
                ),
                *indices,
            )
        )
    return twofold, parts
