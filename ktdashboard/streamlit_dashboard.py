import argparse
from typing import Any
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
import tempfile

from dashboard import Dashboard


class StreamlitDashboard:
    def __init__(self, cachefile: str | None = None, show_table: bool = True):
        self.cachefile = cachefile
        self.model = Dashboard(cachefile) if cachefile else None
        self.df = self.model.data_df if self.model else pd.DataFrame()
        self.plot_height = 600
        self.show_table = show_table

    def load_from_uploaded_file(self, uploaded_file) -> None:
        suffix = os.path.splitext(uploaded_file.name)[1] or ".json"
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        content = uploaded_file.read()
        tf.write(content)
        tf.flush()
        tf.close()
        self.cachefile = tf.name
        self.model = Dashboard(self.cachefile)
        self.df = self.model.data_df

    def plot_scatter(
        self,
        df: pd.DataFrame,
        x: str,
        y: str,
        color: str,
        xscale: str,
        yscale: str,
        palette: str = "Viridis",
        selected: Any = None,
    ) -> Any:
        df_plot = df.copy()

        def jitter(col):
            dtype = df_plot[col].dtype
            if isinstance(dtype, pd.CategoricalDtype) or dtype == object:
                categories = list(pd.Categorical(df_plot[col]).categories)
                mapping = {c: i for i, c in enumerate(categories)}
                arr = df_plot[col].map(mapping).astype(float)
                arr += np.random.normal(scale=0.15, size=len(arr))
                return arr, categories
            else:
                return df_plot[col], None

        x_vals, x_cats = jitter(x)
        y_vals, y_cats = jitter(y)

        df_plot["_x"] = x_vals
        df_plot["_y"] = y_vals

        color_arg = color if color in df_plot.columns else None

        seq = getattr(px.colors.sequential, palette, None)
        color_kwargs = {"color_continuous_scale": seq}

        fig = px.scatter(
            df_plot,
            x="_x",
            y="_y",
            color=color_arg,
            hover_data=df_plot.columns,
            height=self.plot_height,
            labels={"_x": x, "_y": y},
            **color_kwargs,
        )

        if x_cats is not None:
            fig.update_xaxes(
                tickmode="array", tickvals=list(range(len(x_cats))), ticktext=x_cats
            )
        if y_cats is not None:
            fig.update_yaxes(
                tickmode="array", tickvals=list(range(len(y_cats))), ticktext=y_cats
            )

        # Points selected in the table get a bigger dot in the same color
        if selected is not None and len(selected) > 0:
            sel = df_plot[df_plot.index.isin(selected)]
            marker = dict(size=14, line=dict(color="black", width=2))
            if color_arg is not None and pd.api.types.is_numeric_dtype(
                df_plot[color_arg]
            ):
                marker.update(
                    color=sel[color_arg],
                    colorscale=fig.layout.coloraxis.colorscale,
                    cmin=df_plot[color_arg].min(),
                    cmax=df_plot[color_arg].max(),
                    showscale=False,
                )
            elif color_arg is not None:
                # one color per category, copied from the traces that plotly made
                by_name = {t.name: t.marker.color for t in fig.data}
                marker["color"] = [by_name.get(str(v)) for v in sel[color_arg]]
            fig.add_trace(
                go.Scatter(
                    x=sel["_x"],
                    y=sel["_y"],
                    mode="markers",
                    marker=marker,
                    hoverinfo="skip",
                    showlegend=False,
                    name="selected",
                )
            )
            # A fine cross-hair through each selected point (not for big selections)
            if len(sel) <= 20:
                # white on the dark theme, black on the light theme
                theme = getattr(getattr(st, "context", None), "theme", None)
                is_dark = getattr(theme, "type", None) == "dark"
                line = dict(color="white" if is_dark else "black", width=0.5)
                for px_, py_ in zip(sel["_x"], sel["_y"]):
                    fig.add_vline(x=px_, line=line, layer="below")
                    fig.add_hline(y=py_, line=line, layer="below")

        # Keep the zoom when only the table selection changes
        fig.update_layout(uirevision=f"{x}|{y}|{xscale}|{yscale}|{len(df)}")

        if xscale == "log":
            fig.update_xaxes(type="log")
        if yscale == "log":
            fig.update_yaxes(type="log")

        return fig

    def render(self):
        st.set_page_config(layout="wide", page_title="Kernel Tuner Dashboard")

        if self.model is None:
            uploaded = st.sidebar.file_uploader(
                "Upload a cache file", type=["json", "parquet"]
            )
            if uploaded is None:
                st.info("Upload a cache JSON file via the sidebar to get started.")
                return
            try:
                self.load_from_uploaded_file(uploaded)
            except Exception as e:
                st.error(f"Failed to read uploaded file: {e}")
                return

        kernel_name = self.model.kernel_name
        device_name = self.model.device_name

        st.sidebar.markdown(f"**Kernel:** {kernel_name}")
        if device_name:
            st.sidebar.markdown(f"**Device:** {device_name}")

        scalar_value_keys = self.model.scalar_value_keys
        tune_param_keys = self.model.tune_param_keys
        all_tune_params = self.model.all_tune_params

        default_key = self.model.default_key

        yvariable = st.sidebar.selectbox(
            "Y", options=scalar_value_keys, index=scalar_value_keys.index(default_key)
        )
        xvariable = st.sidebar.selectbox(
            "X", options=["index"] + scalar_value_keys, index=0
        )
        colorvariable = st.sidebar.selectbox(
            "Color By",
            options=scalar_value_keys,
            index=scalar_value_keys.index(default_key),
        )
        xscale = st.sidebar.radio("X axis scale", options=["linear", "log"], index=0)
        yscale = st.sidebar.radio("Y axis scale", options=["linear", "log"], index=0)

        # Show table control
        show_table = st.sidebar.checkbox("Show table", value=self.show_table)

        # Color palette chooser (sequential palettes only)
        seq_names = [
            name
            for name in dir(px.colors.sequential)
            if not name.startswith("_")
            and isinstance(getattr(px.colors.sequential, name), list)
        ]
        seq_names = sorted(seq_names)
        default_idx = seq_names.index("Viridis") if "Viridis" in seq_names else 0
        palette = st.sidebar.selectbox(
            "Color palette", options=seq_names, index=default_idx
        )

        # tune param multi-selects
        selections = {}
        for tp in tune_param_keys:
            selections[tp] = st.sidebar.multiselect(
                tp,
                options=all_tune_params[tp],
                default=self.model.default_selection[tp],
            )
            self.model.update_selection(tp, selections[tp])

        filtered_df = self.model.get_filtered_df()

        st.markdown(f"### {self.model.title}")

        plot_height = self.plot_height
        if not show_table:
            plot_height = int(plot_height * 1.5)

        if pd.api.types.is_numeric_dtype(filtered_df[yvariable]):
            table_df = filtered_df.sort_values(yvariable)
        else:
            table_df = filtered_df

        # Rows selected in the table, from the previous run of the script
        selected = []
        table_state = st.session_state.get("ktd_table")
        if show_table and table_state is not None:
            rows = [r for r in table_state.selection.rows if r < len(table_df)]
            selected = table_df.index[rows]

        fig = self.plot_scatter(
            filtered_df,
            xvariable,
            yvariable,
            colorvariable,
            xscale,
            yscale,
            palette=palette,
            selected=selected,
        )

        st.plotly_chart(fig, height=plot_height, width="stretch")

        if show_table:
            st.markdown("---")

            st.dataframe(
                table_df,
                key="ktd_table",
                on_select="rerun",
                selection_mode="multi-row",
            )


def serve_streamlit(cachefile: str | None = None, show_table: bool = True) -> None:
    sd = StreamlitDashboard(cachefile, show_table=show_table)
    sd.render()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="ktdashboard")
    parser.add_argument("filename", nargs="?", help="Path to cache JSON file (optional)")
    parser.add_argument(
        "--table",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable data table (default: enabled)",
    )
    args = parser.parse_args()
    serve_streamlit(args.filename if args.filename else None, show_table=args.table)
