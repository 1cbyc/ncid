import signal

from ncid.experiment import main


def expired(signum, frame):
    raise TimeoutError("Experiment process exceeded its one-hour deadline")


signal.signal(signal.SIGALRM, expired)
signal.alarm(3600)
main()
