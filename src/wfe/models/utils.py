def print_children_device(x, indent=""):
    print (indent + x._get_name(), "--", x.weight.device if 'weight' in dir(x) and x.weight is not None else "")
    for c in x.children():
        print_children_device(c, indent=indent + "  ")
