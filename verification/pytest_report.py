"""Преобразует локальный JUnit XML от pytest в CSV по тестовым случаям."""

import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree

FIELDS = ("component", "case", "status", "max_abs", "split_max_abs", "details")


def report_row(case: ElementTree.Element) -> dict[str, str]:
    outcome = next((child for child in case if child.tag in ("error", "failure", "skipped")), None)
    status, details = "passed", ""
    if outcome is not None:
        status = {"error": "error", "failure": "failed", "skipped": "skipped"}[outcome.tag]
        if outcome.tag == "skipped" and outcome.get("type") == "pytest.xfail":
            status = "xfail"
        details = outcome.get("message", "")
    properties = {
        prop.attrib["name"]: prop.get("value", "") for prop in case.findall("./properties/property")
    }
    return {
        "component": case.get("classname", ""),
        "case": case.attrib["name"],
        "status": status,
        "max_abs": properties.get("max_abs", ""),
        "split_max_abs": properties.get("split_max_abs", ""),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("junit_xml", type=Path)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    cases = ElementTree.parse(args.junit_xml).iter("testcase")
    with args.csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(map(report_row, cases))


if __name__ == "__main__":
    main()
