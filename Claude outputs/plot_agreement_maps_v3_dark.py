def plot_agreement_maps_percentiles_w_agreement_breaks_v3(
    enso_da,
    sst_da,
    season,
    n_rows=4,
    n_cols=2,
    pct=0.15,
    max_n=8,
    n_bins=10,
    cmap="RdBu_r",
    cat_cmap = ListedColormap(["#4393c3", "#d62728"]),
    index_name='Index Name',
    var_name='Var Name',
    title=None,
    disagreement_thresh=1,
    agreement_breaks=None,
    cold_colors=None,
    hot_colors=None,
    save_path=None,              #### MAKE BACKGROUND TRANSPARENT #### e.g. "agreement_DJF.png"
    transparent_neither=False,   #### MAKE BACKGROUND TRANSPARENT #### True = "Neither" cells see-through
    dark=False,                  #### DARK MODE #### white text/lines for dark slides
):
    fg     = "white" if dark else "black"       #### DARK MODE #### main text/line color
    grid_c = "#cfd8d3" if dark else "gray"      #### DARK MODE #### gridlines/edges

    # ── 1. Shared setup ───────────────────────────────────────────────────────
    enso_season = enso_da[season]
    top_years, _, bottom_years, _ = get_tercile_years(enso_season, pct=pct, max_n=max_n)

    sst_season = sst_da[season]
    sst_times  = sst_season["time"].values

    all_data          = sst_season.values
    n_all, nlat, nlon = all_data.shape
    pct_data_all      = np.full_like(all_data, np.nan)

    from scipy.stats import rankdata
    for yi in range(nlat):
        for xi in range(nlon):
            col        = all_data[:, yi, xi]
            valid_mask = np.isfinite(col) & (col != 0)
            if not np.any(valid_mask):
                continue
            ranks             = np.full(n_all, np.nan)
            valid_ranks       = rankdata(col[valid_mask], method="average") / valid_mask.sum() * 100
            ranks[valid_mask] = valid_ranks
            pct_data_all[:, yi, xi] = ranks

    lats = sst_season["lat"].values
    lons = sst_season["lon"].values
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    top_thresh    = (1 - pct) * 100
    bottom_thresh = pct * 100

    if agreement_breaks is None:
        agreement_breaks = [disagreement_thresh]
    breaks = sorted(agreement_breaks)
    n_vis  = len(breaks)

    # ── Resolve colors ────────────────────────────────────────────────────────
    if cold_colors is not None:
        if len(cold_colors) != n_vis:
            raise ValueError(f"cold_colors must have {n_vis} entries")
        blue_list = cold_colors
    else:
        blue_list = [mcolors.to_hex(c) for c in plt.cm.Blues(np.linspace(0.35, 0.85, n_vis))]

    if hot_colors is not None:
        if len(hot_colors) != n_vis:
            raise ValueError(f"hot_colors must have {n_vis} entries")
        red_list = hot_colors
    else:
        red_list = [mcolors.to_hex(c) for c in plt.cm.Reds(np.linspace(0.35, 0.85, n_vis))]

    #### MAKE BACKGROUND TRANSPARENT #### "Neither" is white by default; "#ffffff00" = fully transparent
    neither_color = "#ffffff00" if transparent_neither else "#ffffff"
    colors    = [neither_color] + blue_list + red_list + ["#808080"] # Change color to grey from purple (#7b2d8b)
    n_cats    = 2 * n_vis + 2
    cat_cmap2 = ListedColormap(colors)
    cat_norm2 = BoundaryNorm(np.arange(-0.5, n_cats, 1.0), cat_cmap2.N)

    #cat_cmap = ListedColormap(["#4393c3", "#d62728"])
    cat_norm = BoundaryNorm([0.5, 1.5, 2.5], cat_cmap.N)

    strength_labels = ["Low", "Higher", "Highest"]
    _str = strength_labels[-n_vis:] if n_vis <= 3 else [f"L{i+1}" for i in range(n_vis)]
    cold_labels_ordered = [f"Neg ({_str[lv-1]})" for lv in range(n_vis, 0, -1)]
    hot_labels_ordered  = [f"Pos ({_str[lv-1]})"  for lv in range(1, n_vis + 1)]   #### FIX #### was "Neg"

    # ── 2. Figure layout: double-wide ─────────────────────────────────────────
    total_cols = n_cols * 2
    if title is None:
        title = (
            f"{index_name} & {var_name} | Percentile Rank — {season}\n"
            f"Left: (Top {int(pct*100)}%)   Right: Bottom {int(pct*100)}%)\n"
            f"Disagreement Threshold: {disagreement_thresh} Years"
        )

    fig = plt.figure(figsize=(6 * total_cols, 3.0 * n_rows + 4.2))
    fig.patch.set_alpha(0)       #### MAKE BACKGROUND TRANSPARENT #### figure background
    gs  = fig.add_gridspec(
        n_rows + 3, total_cols,
        height_ratios=[1.75, 0.025] + [1] * n_rows + [0.07],
        hspace=0.25, wspace=0.05,
    )
    fig.subplots_adjust(top=0.90, bottom=0.03)

    # ── 3. Per-phase helper ───────────────────────────────────────────────────
    def draw_phase(phase, col_offset):
        enso_times = sorted(
            bottom_years.values if phase == "bottom" else top_years.values
        )
        phase_label = "(Bottom 15% \n (15th Percentile)" if phase == "bottom" else "(Top 15% \n (85th Percentile)"

        sel_idx = [
            np.where(sst_times == t)[0][0]
            for t in enso_times
            if t in sst_times
        ]
        if len(sel_idx) == 0:
            raise ValueError(f"No matching timestamps for phase={phase}")

        pct_data = pct_data_all[sel_idx]
        n_years  = len(sel_idx)

        in_top    = pct_data > top_thresh
        in_bottom = pct_data < bottom_thresh
        n_hot     = np.sum(in_top,    axis=0)
        n_cold    = np.sum(in_bottom, axis=0)

        def get_level(count_arr, brks):
            level = np.zeros_like(count_arr, dtype=int)
            for i, b in enumerate(brks):
                level[count_arr >= b] = i + 1
            return level

        cold_level    = get_level(n_cold, breaks)
        hot_level     = get_level(n_hot,  breaks)
        both_disagree = (n_hot >= disagreement_thresh) & (n_cold >= disagreement_thresh)
        weak_mixed    = (n_hot > 0) & (n_cold > 0) & ~both_disagree

        category2 = np.zeros((nlat, nlon), dtype=float)
        for lv in range(1, n_vis + 1):
            category2[cold_level == lv] = lv
        for lv in range(1, n_vis + 1):
            category2[hot_level == lv] = n_vis + lv
        category2[weak_mixed]    = 0
        category2[both_disagree] = 2 * n_vis + 1
        all_nan = np.all(~np.isfinite(pct_data), axis=0)
        category2[all_nan] = np.nan

        # Agreement map
        ax2 = fig.add_subplot(gs[0, col_offset:col_offset + n_cols], projection=ccrs.Robinson())
        ax2.set_facecolor("none")    #### MAKE BACKGROUND TRANSPARENT #### agreement-map background
        ax2.set_title(f"{phase_label} [{n_years} years]", fontsize=13, fontweight="bold", pad=6,
                      color=fg)                                                      #### DARK MODE ####
        ax2.coastlines(resolution="110m", linewidth=0.8, color=fg)                    #### DARK MODE ####
        ax2.add_feature(cfeature.BORDERS, linewidth=0.2, linestyle="--", edgecolor=fg) #### DARK MODE ####
        ax2.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                      linewidth=0.5, color=grid_c, alpha=0.3, linestyle="--")        #### DARK MODE ####
        ax2.spines["geo"].set_edgecolor(fg)                                         #### DARK MODE #### map outline
        ax2.pcolormesh(lon_grid, lat_grid, category2,
                       cmap=cat_cmap2, norm=cat_norm2,
                       transform=ccrs.PlateCarree(), shading="auto")

        # Legend (only on left panel to avoid duplication)
        if col_offset == 0:
            from matplotlib.patches import Patch
            legend_order  = list(range(n_vis, 0, -1)) + [0] + list(range(n_vis + 1, 2 * n_vis + 1)) + [2 * n_vis + 1]
            legend_labels = cold_labels_ordered + ["Neither"] + hot_labels_ordered + ["Overlapped"]
            legend_patches = [
                Patch(facecolor=colors[i], edgecolor=grid_c, linewidth=0.5, label=lbl)  #### DARK MODE ####
                for i, lbl in zip(legend_order, legend_labels)
            ]
            leg = ax2.legend(                 #### DARK MODE #### (was ax2.legend)
                handles=legend_patches,
                loc="lower center",
                bbox_to_anchor=(1.05, -0.22),
                ncol=len(legend_patches),
                fontsize=12,          # ← bigger
                frameon=True,
                framealpha=0,         #### MAKE BACKGROUND TRANSPARENT #### legend box (border kept)
                handlelength=2.4,     # ← bigger
                handleheight=1.8,     # ← bigger
                borderpad=0.8,
                columnspacing=1.0,
                labelcolor=fg,        #### DARK MODE #### legend text
            )
            leg.get_frame().set_edgecolor(grid_c)     #### DARK MODE #### legend border

        # Individual year maps
        for i in range(n_rows * n_cols):
            row = 2 + i // n_cols
            col = col_offset + (i % n_cols)
            ax  = fig.add_subplot(gs[row, col], projection=ccrs.Robinson())
            ax.set_facecolor("none")     #### MAKE BACKGROUND TRANSPARENT #### year-map background

            if i >= len(enso_times):
                ax.set_visible(False)
                continue

            t = enso_times[i]
            idx_arr = np.where(sst_times == t)[0]
            if len(idx_arr) == 0:
                ax.set_visible(False)
                continue

            year_pct   = pct_data[sel_idx.index(idx_arr[0])]
            year_label = str(int(str(t)[:4]) + 1) if season == "DJF" else str(t)[:4]

            category = np.full_like(year_pct, np.nan)
            category[year_pct < bottom_thresh] = 1
            category[year_pct > top_thresh]    = 2

            ax.coastlines(resolution="110m", linewidth=0.8, color=fg)                    #### DARK MODE ####
            ax.add_feature(cfeature.BORDERS, linewidth=0.2, linestyle="--", edgecolor=fg) #### DARK MODE ####
            ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                         linewidth=0.5, color=grid_c, alpha=0.3, linestyle="--")        #### DARK MODE ####
            ax.spines["geo"].set_edgecolor(fg)                                         #### DARK MODE ####
            ax.pcolormesh(lon_grid, lat_grid, category,
                          cmap=cat_cmap, norm=cat_norm,
                          transform=ccrs.PlateCarree(), shading="auto")
            ax.set_title(year_label, fontsize=14, fontweight="bold", pad=4, color=fg)  #### DARK MODE ####

    # ── 4. Draw both phases ───────────────────────────────────────────────────
    draw_phase("top",    col_offset=0)
    draw_phase("bottom", col_offset=n_cols)

    from matplotlib.lines import Line2D

    # Get y extent from the first and last data rows in gs
    top_y    = gs[2, 0].get_position(fig).y1   # top of row 2
    bottom_y = gs[n_rows + 1, 0].get_position(fig).y0  # bottom of last data row

    fig.add_artist(
        Line2D(
            [0.5, 0.5], [bottom_y, top_y],
            transform=fig.transFigure,
            color=grid_c,             #### DARK MODE #### (was "gray")
            linewidth=1.2,
            linestyle="--",
            alpha=0.6,
        )
    )

    # ── 5. Shared colorbar ────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cat_cmap, norm=cat_norm)
    sm.set_array([])
    cbar_ax = fig.add_subplot(gs[-1, :])
    cbar_ax.set_facecolor("none")    #### MAKE BACKGROUND TRANSPARENT #### colorbar axis background
    cbar    = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal",
                           ticks=[1, 2], extend="neither")
    cbar.ax.set_xticklabels(
        [f"Neg (<{int(bottom_thresh)}th pct)", f"Pos (>{int(top_thresh)}th pct)"],
        fontsize=11,
        color=fg,                    #### DARK MODE ####
    )
    cbar.set_label(
        f"{var_name} percentile tail (ranked across all years)", fontsize=12, fontweight="bold",
        color=fg,                    #### DARK MODE ####
    )
    cbar.ax.tick_params(colors=fg)   #### DARK MODE #### tick marks
    cbar.outline.set_edgecolor(fg)   #### DARK MODE #### colorbar border

    plt.suptitle(title, fontsize=16, fontweight="bold", y=0.97, color=fg)   #### DARK MODE ####
    plt.subplots_adjust(top=0.90)

    #### MAKE BACKGROUND TRANSPARENT #### must save with transparent=True, BEFORE plt.show()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)

    plt.show()
