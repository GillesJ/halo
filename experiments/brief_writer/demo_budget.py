"""Monthly spend guard of the demo Space: its awake seconds per UTC month in a ledger on the Hub, charged one step
ahead of the clock, and a self-pause once they cost the month's budget."""

import json
import logging
import os
import time
from pathlib import Path

from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

logger = logging.getLogger(__name__)

LEDGER_FILE = "ledger.json"
# The container start before the app runs, billed but unseen by the app: measured at 6 s to 2 min.
BOOT_SECONDS = 120
STEP_SECONDS = 300
SAVE_ATTEMPTS = 3


def month():
    return time.strftime("%Y-%m", time.gmtime())


def load_ledger(api, repo):
    """The ledger of dataset ``repo``: awake seconds by UTC month, empty before the first charge."""
    try:
        return json.loads(
            Path(api.hf_hub_download(repo, LEDGER_FILE, repo_type="dataset")).read_text(encoding="utf-8")
        )
    except EntryNotFoundError:
        return {}


class Budget:
    """Charges the Space's awake time to the ledger in dataset ``repo`` and pauses ``space`` once this month's charge
    at ``hourly_usd`` reaches ``budget_usd``. ``api`` is an ``HfApi`` with write access to both."""

    def __init__(self, api, repo, space, budget_usd, hourly_usd, step=STEP_SECONDS):
        self.api, self.repo, self.space = api, repo, space
        self.budget_usd, self.hourly_usd, self.step = budget_usd, hourly_usd, step

    def start(self):
        """Charges the boot and the first step; pauses the Space and returns False when the month is spent."""
        self.verify_access()
        return self._settle(self.charge(BOOT_SECONDS + self.step))

    def verify_access(self):
        """Raises ``SystemExit`` when the token cannot see the Space or the ledger's dataset, before anything is
        charged: a token that cannot see the Space cannot pause it."""
        for name, info in ((self.space, self.api.space_info), (self.repo, self.api.dataset_info)):
            try:
                info(name)
            except RepositoryNotFoundError:
                raise SystemExit(
                    f"the budget token cannot see {name}: add it to the token's repositories with write access"
                ) from None

    def watch(self, stop):
        """Charges each next step until ``stop`` is set or the Space is paused. Exits the process when the ledger
        cannot be saved ``SAVE_ATTEMPTS`` times running, or the pause fails: the Space must not run uncounted."""
        owed, failures = 0, 0
        while not stop.wait(self.step):
            owed += self.step
            try:
                total = self.charge(owed)
            except Exception:
                failures += 1
                logger.exception("budget: ledger save %d of %d failed", failures, SAVE_ATTEMPTS)
                if failures >= SAVE_ATTEMPTS:
                    self._exit("the ledger cannot be saved")
                continue
            owed, failures = 0, 0
            try:
                if not self._settle(total):
                    return
            except Exception:
                logger.exception("budget: pausing %s failed", self.space)
                self._exit("the Space cannot pause itself")

    def charge(self, seconds):
        """Adds ``seconds`` to this month's ledger entry on the Hub; returns the month's total seconds."""
        ledger, key = load_ledger(self.api, self.repo), month()
        ledger[key] = ledger.get(key, 0) + seconds
        self.api.upload_file(
            path_or_fileobj=(json.dumps(ledger, indent=1, sort_keys=True) + "\n").encode(),
            path_in_repo=LEDGER_FILE,
            repo_id=self.repo,
            repo_type="dataset",
            commit_message=f"ledger: {key} at {ledger[key]} s",
        )
        return ledger[key]

    def spent_usd(self, seconds):
        return seconds * self.hourly_usd / 3600

    def _settle(self, total):
        spent = self.spent_usd(total)
        if spent < self.budget_usd:
            logger.info("budget: $%.2f of $%.2f this month, counted to the next step", spent, self.budget_usd)
            return True
        logger.warning("budget: $%.2f of $%.2f spent this month; pausing %s", spent, self.budget_usd, self.space)
        self.api.pause_space(self.space)
        return False

    def _exit(self, reason):
        logger.critical("budget: %s; exiting so that %s stops billing", reason, self.space)
        os._exit(1)
