from time import time

def probefn():
    """
    dummy function to make sure the package is well imported
    """
    print('probe fn in utils.py')

    
class ElapsedTimes:
    def __init__(self):
        self.start_times = {}
        self.elapsed_times = {}

    def start(self, key):
        self.start_times[key] = time()

    def stop(self, key):
        if key not in self.elapsed_times.keys():
            self.elapsed_times[key] = 0

        if key in self.start_times.keys():
            self.elapsed_times[key] += time() - self.start_times[key]

    def __repr__(self):
        return str(self.elapsed_times)
