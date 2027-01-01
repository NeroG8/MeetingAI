"""Use the v2 benchmark harness with an already available, trusted v1 package."""

import argparse
from pathlib import Path

import meetingai


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if meetingai.__version__ != "0.1.0":
        parser.error("Select the Python environment or PYTHONPATH for frozen MeetingAI v0.1.0.")
    # Preserve v1 module priority. Only the v2 evaluation modules are absent in v1.
    meetingai.__path__.append(str(Path(__file__).resolve().parents[1] / "src" / "meetingai"))
    from meetingai import evaluation
    from meetingai.errors import MeetingAIError

    args = argparse.Namespace(eval_action="run", variant="A", agent_log=None, out=options.out)
    try:
        _, message = evaluation.execute(args)
    except (OSError, MeetingAIError) as exc:
        parser.error(str(exc))
    print(message)


if __name__ == "__main__":
    main()
