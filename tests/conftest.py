import json
import sys
from pathlib import Path

import pytest

from policy_tree.engine import UsiEngine
from policy_tree.policies import Policy

FAKE_ENGINE = Path(__file__).with_name("fake_engine.py")


class FakeEngines:
    """疑似エンジンの台本を作り、UsiEngine として起動する."""

    def __init__(self, directory):
        self.directory = directory
        self.config = directory / "engine.json"
        self.engines = []

    def write(self, *, default=(), script=None, options=()):
        self.config.write_text(
            json.dumps({"default": list(default), "script": script or {}, "options": list(options)}),
            encoding="utf-8",
        )
        return [str(FAKE_ENGINE), str(self.config)]

    def start(self, *, engine_options=None, hang_timeout=5.0, log=None, **config):
        args = self.write(**config)
        engine = UsiEngine(
            sys.executable, args=args, options=engine_options, hang_timeout=hang_timeout, log=log
        )
        self.engines.append(engine)
        return engine

    @property
    def received(self):
        return Path(str(self.config) + ".received").read_text(encoding="utf-8").splitlines()


@pytest.fixture
def fake_engines(tmp_path):
    engines = FakeEngines(tmp_path)
    yield engines
    for engine in engines.engines:
        engine.close()


class TablePolicy(Policy):
    """テスト用の方策。{現局面からの指し手の列: {指し手: 選択率}} をそのまま返す."""

    kind = "table"
    default_name = "表"

    def __init__(self, root, table, name="表", **kwargs):
        super().__init__(name=name, **kwargs)
        self.root, self.table, self.calls = root, table, []

    def _infer(self, games):
        self.calls.append(len(games))
        return [self.table[game.moves[len(self.root.moves) :]] for game in games]
