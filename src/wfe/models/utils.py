def print_children_device(x, indent=""):
    print (indent + x._get_name(), "--", x.weight.device if 'weight' in dir(x) and x.weight is not None else "")
    for c in x.children():
        print_children_device(c, indent=indent + "  ")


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

    def save(self):
        fname = f'elapsed_times_pid_{os.getpid()}.json'
        with open(fname, "w") as f:
            json.dumps(f, self.elapsed_times)


    def __repr__(self):
        return str(self.elapsed_times)

