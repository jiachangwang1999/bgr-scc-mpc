# -*- coding: utf-8 -*-

def fit_legend(fig, max_frac=0.965, min_fs=11.0, step=0.5):
    if not fig.legends:
        return
    leg = fig.legends[0]
    txts = leg.get_texts()
    if not txts:
        return
    W = fig.bbox.width
    for _ in range(40):
        fig.canvas.draw()
        if leg.get_window_extent().width <= max_frac * W:
            break
        fs = txts[0].get_fontsize()
        if fs <= min_fs:
            break
        for t in txts:
            t.set_fontsize(max(min_fs, fs - step))
    fig.canvas.draw()
    bb = leg.get_window_extent()
    print("   [legend] fs=%.1f  width=%.3f of figure" %
          (txts[0].get_fontsize(), bb.width / W))
