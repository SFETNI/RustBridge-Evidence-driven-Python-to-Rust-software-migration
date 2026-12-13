"""On GitHub Actions, name each failing test in a public annotation (job logs need a signed-in reader)."""
import os


def pytest_runtest_logreport(report):
    if report.failed and os.environ.get("GITHUB_ACTIONS") == "true":
        crash = getattr(report.longrepr, "reprcrash", None)
        message = (crash.message if crash else str(report.longrepr))[:1500]
        for char, code in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
            message = message.replace(char, code)
        print(f"\n::error title={report.nodeid.replace(',', ' ').replace('::', ' > ')}::{message}", flush=True)
