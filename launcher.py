"""Entry point for the exe. Logs startup stages so failures are diagnosable."""
import sys, os, traceback, time
HERE = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
LOG = os.path.join(HERE, "startup.log")
os.environ["CPUVS_LOG"] = LOG
def log(m):
    try: open(LOG, "a").write("%s %s\n" % (time.strftime("%H:%M:%S"), m))
    except Exception: pass
if __name__ == "__main__":
    try:
        log("launch")
        import multiprocessing; multiprocessing.freeze_support()
        import app; log("app imported")
        app.main(log)
    except BaseException:
        log("CRASH\n" + traceback.format_exc())
        if "--selftest" in sys.argv or "--e2e" in sys.argv: os._exit(1)
        raise
