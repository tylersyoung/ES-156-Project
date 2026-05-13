import matplotlib.pyplot as plt

def set_ieee_style(double_column=False):
    width = 7.16 if double_column else 3.5
    height = width * 0.75 
    
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif', 'serif'],
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.titlesize': 12,
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'grid.alpha': 0.5,
        'grid.linestyle': '--',
        'axes.grid': True,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'figure.figsize': (width, height),
        'mathtext.fontset': 'stix', # LaTeX-like math font
    })
