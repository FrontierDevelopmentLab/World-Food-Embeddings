import matplotlib.pyplot as plt

def subplots(n_imgs, n_cols, usizex=3, usizey=3 ):
    n_rows = n_imgs//n_cols + int(n_imgs%n_cols!=0)
    fig = plt.figure(figsize=(n_cols*usizex, n_rows*usizey))
    
    for i in range(n_imgs):
        ax = fig.add_subplot(n_rows, n_cols, i+1)
        yield ax