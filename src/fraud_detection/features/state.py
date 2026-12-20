r"""Incremental account state for point-in-time features.

:func:`fraud_detection.features.build.build_features` computes every feature
from a complete chronological log. A scoring service sees transactions one
step at a time and cannot rebuild the history of each account on every
request. :class:`AccountStateStore` keeps the sufficient statistics of the
point-in-time features per account and updates them as steps close, so that
the features of a new transaction are a lookup rather than a scan of the log.

For each account :math:`u` in role :math:`r` the store holds the count
:math:`n`, a reference amount :math:`c` (the smallest amount in the first step
of :math:`u`), the shifted sums :math:`S_1 = \sum (a_i - c)` and
:math:`S_2 = \sum (a_i - c)^2`, and the latest step. The mean and population
variance follow as

.. math::

    \bar a = c + S_1 / n, \qquad \hat\sigma^2 = S_2 / n - (S_1 / n)^2,

the same shifted form the batch code uses. The network features need the set
of distinct senders and the inflow and transfer-inflow counts of each account,
the second-order features the set of accounts two transfers upstream of each
account, and the histories keep the last :math:`L` elements in a bounded deque. The
window aggregates keep, per account and role, the transfer count and amount of
each of the last :math:`h` steps in which the account sent or received a
transfer; older steps are dropped as the open step advances. The pass-through
group keeps the transfer inflow and the outflow of the last steps in the same way,
and the step in which each account last received a transfer.

Rows of one step are buffered until a later step arrives, because the batch
features exclude same-step rows (PaySim records no order within an hour). A
step is therefore committed to the statistics only when it is closed, and
rows from a step earlier than the open one are rejected.
"""

from __future__ import annotations

import hashlib
import pickle
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.config import FeaturesConfig
from fraud_detection.features.build import (
    ACCOUNT_ROLES,
    add_balance_features,
    add_transaction_features,
    feature_columns,
)
from fraud_detection.features.network import NETWORK_FEATURES, SECOND_ORDER_FEATURES
from fraud_detection.features.pass_through import (
    OUTFLOW_TYPES,
    PASS_THROUGH_FEATURES,
)
from fraud_detection.features.sequence import (
    HISTORY_SOURCE_FEATURES,
    history_column,
)
from fraud_detection.features.window import WINDOW_FEATURES


@dataclass(slots=True)
class AccountMoments:
    """Sufficient statistics of the earlier amounts of one account."""

    count: int = 0
    reference: float = float("nan")
    shifted_sum: float = 0.0
    shifted_sq_sum: float = 0.0
    last_step: int = 0


@dataclass(slots=True)
class AccountInflows:
    """Earlier payments received by one account."""

    count: int = 0
    transfers: int = 0
    senders: set[str] = field(default_factory=set)


# Per account: (step, transfer count, transfer amount) of recent steps
TransferWindow = deque[tuple[int, int, float]]
# Per account: (step, transfer inflow, outflow) of recent steps
FlowWindow = deque[tuple[int, float, float]]

STATE_FORMAT_VERSION = 1


class StepOrderError(ValueError):
    """Raised when rows arrive for a step that the store has already closed."""


class AccountStateStore:
    """Point-in-time feature state updated one step at a time.

    Parameters
    ----------
    config
        Feature switches, as for :func:`~fraud_detection.features.build.build_features`.
    time_column
        Integer time index.

    Notes
    -----
    Feeding a log step by step through :meth:`process` gives the same feature
    values as ``build_features`` on the whole log, up to floating-point
    summation order. Memory grows with the number of distinct accounts and,
    for the distinct-sender feature, with the number of distinct
    sender-receiver pairs. The second-order group adds the number of distinct
    pairs of accounts joined by two transfers.
    """

    def __init__(
        self, config: FeaturesConfig | None = None, time_column: str = "step"
    ) -> None:
        self.config = config or FeaturesConfig()
        self.time_column = time_column
        self.moments: dict[str, dict[str, AccountMoments]] = {
            role: {} for role in ACCOUNT_ROLES
        }
        self.inflows: dict[str, AccountInflows] = {}
        self.transfer_senders: dict[str, set[str]] = {}
        self.second_order: dict[str, set[str]] = {}
        self.histories: dict[str, dict[str, deque]] = {
            role: {} for role in self.config.history_roles
        }
        self.windows: dict[str, dict[str, TransferWindow]] = {
            role: {} for role in ACCOUNT_ROLES
        }
        self.flows: dict[str, FlowWindow] = {}
        self.last_inflow: dict[str, int] = {}
        self.open_step: int | None = None
        self._pending: list[pd.DataFrame] = []

    @classmethod
    def from_log(
        cls,
        log: pd.DataFrame,
        config: FeaturesConfig | None = None,
        time_column: str = "step",
    ) -> AccountStateStore:
        """State after replaying a chronological log, e.g. the training data.

        The last step of the log stays open, so transactions that arrive
        later in the same step are still excluded from each other's features.
        """
        store = cls(config, time_column)
        store.update(log)
        return store

    def summary(self) -> dict[str, int | None]:
        """Format version, open step, and size of the state."""
        return {
            "format_version": STATE_FORMAT_VERSION,
            "open_step": self.open_step,
            "accounts": self.n_accounts,
            "pending_rows": sum(len(rows) for rows in self._pending),
        }

    @property
    def n_accounts(self) -> int:
        """Number of distinct accounts with committed history in any role."""
        names: set[str] = set(self.inflows)
        for table in self.moments.values():
            names.update(table)
        return len(names)

    def features(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Features of the rows of one step from the history before that step.

        The batch is not added to the state; call :meth:`update` for that.

        Parameters
        ----------
        batch
            Raw transactions, all with the same step, no earlier than the
            open step.

        Returns
        -------
        pandas.DataFrame
            ``batch`` with the columns of
            :func:`~fraud_detection.features.build.feature_columns` appended.
        """
        step = self._single_step(batch)
        self._advance_to(step)
        rows = add_transaction_features(batch)
        parts = [rows, self._account_features(rows, step)]
        if self.config.network_features:
            parts.append(self._network_features(rows))
        if self.config.second_order_network:
            parts.append(self._second_order_features(rows))
        if self.config.window_steps > 0:
            parts.append(self._window_features(rows, step))
        if self.config.pass_through_steps > 0:
            parts.append(self._pass_through_features(rows, step))
        result = pd.concat(parts, axis=1)
        if self.config.balance_features:
            result = add_balance_features(result)
        if self.config.history_length > 0:
            result = pd.concat([result, self._history_features(rows, step)], axis=1)
        return result

    def update(self, batch: pd.DataFrame) -> None:
        """Add raw transactions to the state.

        Rows of the open step are buffered and committed once a later step
        arrives. Rows from several later steps are committed in step order.
        """
        if batch.empty:
            return
        for step, rows in self._by_step(batch):
            self._advance_to(step)
            self._pending.append(rows)

    def process(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Compute features step by step and absorb each step into the state.

        Parameters
        ----------
        batch
            Raw transactions from one or more steps, none earlier than the
            open step. Row order does not matter.

        Returns
        -------
        pandas.DataFrame
            Feature table aligned with ``batch.index``.
        """
        if batch.empty:
            columns = [*batch.columns, *feature_columns(self.config)]
            return batch.reindex(columns=columns)
        parts = []
        for _, rows in self._by_step(batch):
            parts.append(self.features(rows))
            self.update(rows)
        return pd.concat(parts).loc[batch.index]

    def flush(self) -> None:
        """Commit the buffered step, e.g. at the end of a replayed log."""
        if self._pending and self.open_step is not None:
            self._commit(pd.concat(self._pending), self.open_step)
        self._pending = []

    def _by_step(self, batch: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame]]:
        steps = batch[self.time_column].to_numpy(dtype="int64")
        for step, rows in batch.groupby(steps, sort=True):
            yield int(step), rows

    def _single_step(self, batch: pd.DataFrame) -> int:
        steps = np.unique(batch[self.time_column].to_numpy(dtype="int64"))
        if len(steps) != 1:
            raise ValueError(
                f"features() expects rows from exactly one step, got {len(steps)}."
            )
        return int(steps[0])

    def _advance_to(self, step: int) -> None:
        if self.open_step is None:
            self.open_step = step
            return
        if step < self.open_step:
            raise StepOrderError(
                f"Step {step} arrived after step {self.open_step} was opened."
            )
        if step > self.open_step:
            self.flush()
            self.open_step = step

    def _commit(self, rows: pd.DataFrame, step: int) -> None:
        amount = rows["amount"].to_numpy(dtype="float64")
        for role, column in ACCOUNT_ROLES.items():
            self._commit_moments(
                role, rows[column].astype(str).to_numpy(), amount, step
            )
        self._commit_inflows(rows)
        if self.config.second_order_network:
            self._commit_second_order(rows)
        if self.config.window_steps > 0:
            self._commit_windows(rows, step)
        if self.config.pass_through_steps > 0:
            self._commit_flows(rows, step)
        if self.config.history_length > 0:
            self._commit_histories(add_transaction_features(rows), step)

    def _commit_moments(
        self, role: str, keys: np.ndarray, amount: np.ndarray, step: int
    ) -> None:
        table = self.moments[role]
        codes, accounts = pd.factorize(keys)
        n = len(accounts)
        first_min = np.full(n, np.inf)
        np.minimum.at(first_min, codes, amount)
        states = [table.get(key) for key in accounts]
        reference = np.array(
            [s.reference if s else first_min[i] for i, s in enumerate(states)]
        )
        shifted = amount - reference[codes]
        counts = np.bincount(codes, minlength=n)
        sums = np.bincount(codes, weights=shifted, minlength=n)
        sq_sums = np.bincount(codes, weights=shifted**2, minlength=n)
        for i, key in enumerate(accounts):
            state = states[i]
            if state is None:
                state = table[key] = AccountMoments(reference=float(reference[i]))
            state.count += int(counts[i])
            state.shifted_sum += float(sums[i])
            state.shifted_sq_sum += float(sq_sums[i])
            state.last_step = step

    def _commit_inflows(self, rows: pd.DataFrame) -> None:
        orig = rows["nameOrig"].astype(str).to_numpy()
        dest = rows["nameDest"].astype(str).to_numpy()
        is_transfer = (rows["type"].astype(str) == "TRANSFER").to_numpy()
        for sender, receiver, transfer in zip(orig, dest, is_transfer, strict=True):
            state = self.inflows.get(receiver)
            if state is None:
                state = self.inflows[receiver] = AccountInflows()
            state.count += 1
            state.transfers += int(transfer)
            state.senders.add(sender)

    def _commit_second_order(self, rows: pd.DataFrame) -> None:
        transfers = rows[rows["type"].astype(str) == "TRANSFER"]
        hops = {
            (sender, receiver)
            for sender, receiver in zip(
                transfers["nameOrig"].astype(str),
                transfers["nameDest"].astype(str),
                strict=True,
            )
            if sender != receiver
        }
        # Both hops of a path may fall in the step, so all first hops go in first
        for sender, receiver in hops:
            self.transfer_senders.setdefault(receiver, set()).add(sender)
        for sender, receiver in hops:
            upstream = self.transfer_senders.get(sender, set()) - {receiver}
            if upstream:
                self.second_order.setdefault(receiver, set()).update(upstream)

    def _commit_windows(self, rows: pd.DataFrame, step: int) -> None:
        transfers = rows[rows["type"].astype(str) == "TRANSFER"]
        amount = transfers["amount"].to_numpy(dtype="float64")
        # Entries older than this cannot enter the window of any later step
        oldest = step + 1 - self.config.window_steps
        for role, column in ACCOUNT_ROLES.items():
            table = self.windows[role]
            codes, accounts = pd.factorize(transfers[column].astype(str).to_numpy())
            counts = np.bincount(codes, minlength=len(accounts))
            sums = np.bincount(codes, weights=amount, minlength=len(accounts))
            for i, key in enumerate(accounts):
                window = table.get(key)
                if window is None:
                    window = table[key] = deque()
                window.append((step, int(counts[i]), float(sums[i])))
            _drop_before(table, oldest)

    def _commit_flows(self, rows: pd.DataFrame, step: int) -> None:
        types = rows["type"].astype(str)
        sender = rows["nameOrig"].astype(str)
        receiver = rows["nameDest"].astype(str)
        amount = rows["amount"].astype("float64")
        into = (types == "TRANSFER") & (sender != receiver)
        out = types.isin(OUTFLOW_TYPES) & (sender != receiver)
        inflow = amount[into].groupby(receiver[into]).sum().to_dict()
        outflow = amount[out].groupby(sender[out]).sum().to_dict()
        self.last_inflow.update(dict.fromkeys(inflow, step))
        for key, received in inflow.items():
            flows = self.flows.setdefault(key, deque())
            flows.append((step, received, outflow.pop(key, 0.0)))
        for key, sent in outflow.items():
            # Without an earlier inflow in the window there is nothing to send on
            if key in self.flows:
                self.flows[key].append((step, 0.0, sent))
        _drop_before(self.flows, step + 1 - self.config.pass_through_steps)

    def _commit_histories(self, rows: pd.DataFrame, step: int) -> None:
        values = rows[list(HISTORY_SOURCE_FEATURES)].to_numpy(dtype="float64")
        # Same within-step order as the batch code: ascending by feature values
        order = np.lexsort(values.T[::-1])
        for role, table in self.histories.items():
            keys = rows[ACCOUNT_ROLES[role]].astype(str).to_numpy()
            for i in order:
                history = table.get(keys[i])
                if history is None:
                    history = table[keys[i]] = deque(maxlen=self.config.history_length)
                history.append((step, values[i]))

    def _account_features(self, rows: pd.DataFrame, step: int) -> pd.DataFrame:
        columns: dict[str, np.ndarray] = {}
        for role, column in ACCOUNT_ROLES.items():
            table = self.moments[role]
            states = [table.get(k) for k in rows[column].astype(str)]
            count = np.array([s.count if s else 0 for s in states], dtype="int32")
            mean, std, since = (np.full(len(states), np.nan) for _ in range(3))
            for i, state in enumerate(states):
                if state is None:
                    continue
                shifted_mean = state.shifted_sum / state.count
                var = state.shifted_sq_sum / state.count - shifted_mean**2
                mean[i] = state.reference + shifted_mean
                std[i] = np.sqrt(max(var, 0.0))
                since[i] = step - state.last_step
            columns[f"{role}_prior_count"] = count
            columns[f"{role}_prior_amount_mean"] = mean
            columns[f"{role}_prior_amount_std"] = std
            columns[f"{role}_steps_since_prev"] = since
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (
                rows["amount"].to_numpy(dtype="float64")
                / columns["orig_prior_amount_mean"]
            )
        columns["amount_to_orig_prior_mean"] = np.where(
            np.isfinite(ratio), ratio, np.nan
        )
        return pd.DataFrame(columns, index=rows.index)

    def _network_features(self, rows: pd.DataFrame) -> pd.DataFrame:
        empty = AccountInflows()
        dest = [self.inflows.get(k, empty) for k in rows["nameDest"].astype(str)]
        orig = [self.inflows.get(k, empty) for k in rows["nameOrig"].astype(str)]
        inflows = np.array([s.count for s in dest], dtype="float64")
        transfers = np.array([s.transfers for s in dest], dtype="float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(inflows > 0, transfers / inflows, np.nan)
        frame = pd.DataFrame(
            {
                "dest_prior_distinct_senders": np.array(
                    [len(s.senders) for s in dest], dtype="int32"
                ),
                "dest_prior_transfer_share": share,
                "orig_prior_inflow_count": np.array(
                    [s.count for s in orig], dtype="int32"
                ),
                "orig_prior_transfer_inflows": np.array(
                    [s.transfers for s in orig], dtype="int32"
                ),
            },
            index=rows.index,
        )
        return frame[list(NETWORK_FEATURES)]

    def _second_order_features(self, rows: pd.DataFrame) -> pd.DataFrame:
        columns = {
            f"{role}_prior_second_order_senders": np.array(
                [len(self.second_order.get(k, ())) for k in rows[column].astype(str)],
                dtype="int32",
            )
            for role, column in ACCOUNT_ROLES.items()
        }
        return pd.DataFrame(columns, index=rows.index)[list(SECOND_ORDER_FEATURES)]

    def _window_features(self, rows: pd.DataFrame, step: int) -> pd.DataFrame:
        start = step - self.config.window_steps
        columns: dict[str, np.ndarray] = {}
        for role, column in ACCOUNT_ROLES.items():
            table = self.windows[role]
            keys = rows[column].astype(str)
            count = np.zeros(len(rows), dtype="int32")
            total = np.zeros(len(rows))
            for i, key in enumerate(keys):
                for when, n, amount in table.get(key, ()):
                    if start <= when < step:
                        count[i] += n
                        total[i] += amount
            columns[f"{role}_window_transfer_count"] = count
            columns[f"{role}_window_transfer_sum"] = total
        return pd.DataFrame(columns, index=rows.index)[list(WINDOW_FEATURES)]

    def _pass_through_features(self, rows: pd.DataFrame, step: int) -> pd.DataFrame:
        start = step - self.config.pass_through_steps
        columns: dict[str, np.ndarray] = {}
        for role, column in ACCOUNT_ROLES.items():
            share, since = (np.full(len(rows), np.nan) for _ in range(2))
            for i, key in enumerate(rows[column].astype(str)):
                if key not in self.last_inflow:
                    continue
                since[i] = step - self.last_inflow[key]
                received = unsent = 0.0
                for when, inflow, outflow in self.flows.get(key, ()):
                    if when >= start:
                        received += inflow
                        unsent = max(unsent + inflow - outflow, 0.0)
                if received > 0:
                    share[i] = 1.0 - unsent / received
            columns[f"{role}_pass_through_share"] = share
            columns[f"{role}_steps_since_transfer_inflow"] = since
        return pd.DataFrame(columns, index=rows.index)[list(PASS_THROUGH_FEATURES)]

    def _history_features(self, rows: pd.DataFrame, step: int) -> pd.DataFrame:
        length = self.config.history_length
        n_source = len(HISTORY_SOURCE_FEATURES)
        parts = []
        for role, table in self.histories.items():
            block = np.full((len(rows), length, n_source + 1), np.nan)
            keys = rows[ACCOUNT_ROLES[role]].astype(str)
            for i, key in enumerate(keys):
                history = table.get(key, ())
                # Most recent element first, matching lag 1 in the batch code
                for lag, (when, values) in enumerate(reversed(history)):
                    block[i, lag, :n_source] = values
                    block[i, lag, n_source] = step - when
            names = [
                history_column(role, lag, feature)
                for lag in range(1, length + 1)
                for feature in (*HISTORY_SOURCE_FEATURES, "steps_before")
            ]
            parts.append(
                pd.DataFrame(
                    block.reshape(len(rows), -1), columns=names, index=rows.index
                )
            )
        return pd.concat(parts, axis=1)


def _drop_before(
    table: dict[str, TransferWindow] | dict[str, FlowWindow], oldest: int
) -> None:
    """Drop window entries of steps before ``oldest`` and emptied accounts."""
    for key in list(table):
        window = table[key]
        while window and window[0][0] < oldest:
            window.popleft()
        if not window:
            del table[key]


def save_state(store: AccountStateStore, path: Path) -> str:
    """Pickle a state store and return the SHA-256 digest of the file.

    The pickle is only meant to be read back by :func:`load_state` from a
    trusted location, as for the model file of an artifact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump((STATE_FORMAT_VERSION, store), fh)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_state(path: Path) -> AccountStateStore:
    """Read a state store written by :func:`save_state`.

    Raises
    ------
    ValueError
        If the file holds another state format version.
    """
    with path.open("rb") as fh:
        version, store = pickle.load(fh)
    if version != STATE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported state format {version}; expected {STATE_FORMAT_VERSION}."
        )
    return store
