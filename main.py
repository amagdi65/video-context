import argparse
import json

import pipeline
from config import Config


def main() -> None:
    parser = argparse.ArgumentParser(description="Meeting video -> named, verified transcript.")
    parser.add_argument("video", help="Path to the meeting video file.")
    parser.add_argument("--roster", help="Optional JSON file with a list of attendee names.")
    args = parser.parse_args()

    roster = None
    if args.roster:
        with open(args.roster, encoding="utf-8") as f:
            roster = json.load(f)

    cfg = Config.from_env()
    result_path = pipeline.run(args.video, cfg, roster=roster)
    print(f"Done. Result: {result_path}")


if __name__ == "__main__":
    main()
