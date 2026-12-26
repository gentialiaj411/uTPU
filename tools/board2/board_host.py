"""Set up the flash of a board that runs the joined design (rtl/board2/boolean_batch_top.sv). Never used on a real board.

  python tools/board2/board_host.py --port COM5 info           # is the flash set up as this build needs it?
  python tools/board2/board_host.py --port COM5 enable-quad    # needed once: the design reads the flash over four wires
  python tools/board2/board_host.py selftest                   # against a stand-in for the board

The commands are those of tools/board/boolean_host.py, which refuses this build: it only knows builds 1 and 2, and saved results depend on that
file staying as it is. This build answers 3. It reads the flash like build 2, so it needs the same setting.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "board"))
import boolean_host as old  # noqa: E402

old.BUILD_LC[3] = old.BUILD_LC[2]
old.BUILD_NAME[3] = "several tokens per pass, DDR (EDh, LC=00)"


class Board(old.Board):
    def ping(self):
        """The board refuses flash commands while a text is open, so any text is closed first."""
        self.new_sequence()
        return super().ping()


def selftest() -> None:
    stub = old.Stub(version=3)
    board = Board(stub)
    assert board.ping() == 3 and not board.info()["compatible"]
    assert board.enable_quad() == ("set", 0x02) and board.enable_quad()[0] == "already set" and board.info()["compatible"]
    assert stub.log[0] == b"X"
    try:
        Board(old.Stub(version=4)).ping()
    except old.BuildVersionError:
        print("selftest ok")
    else:
        raise SystemExit("an unknown build was accepted")


if __name__ == "__main__":
    if "selftest" in sys.argv[1:]:
        selftest()
    else:
        old.Board = Board
        old.main()
