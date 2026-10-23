import re
import sys
import time
import unittest

from nvitop_cluster.nvitop_cluster import (
    _format_running_time,
    ProbeStreams,
    _marquee,
    util_level_code,
    _history_chart,
    _history_key,
    _update_history,
    render_dashboard,
)


def fake_results(hosts=8, gpus_per_host=8):
    results = []
    for host_index in range(hosts):
        gpus = []
        procs = []
        for gpu_index in range(gpus_per_host):
            gpus.append(
                {
                    "index": gpu_index,
                    "name": "NVIDIA H800",
                    "util": 30 + gpu_index * 9,
                    "mem_used": 35840 + gpu_index * 512,
                    "mem_total": 81920,
                    "temp": 39 + gpu_index,
                    "power": 140 + gpu_index * 20,
                }
            )
            procs.append(
                {
                    "gpu_index": gpu_index,
                    "pid": 100000 + host_index * 10 + gpu_index,
                    "user": "root",
                    "cmdline": (
                        "/long/env/bin/python app/video_temporal/launch.py "
                        "--fname /very/long/run/name/that/must/not/wrap"
                    ),
                    "elapsed": 90061 + host_index,
                    "resolved": True,
                }
            )
        suffix = " (local)" if host_index == 0 else ""
        results.append(
            (f"10.48.40.{90 + host_index}{suffix}", {"gpus": gpus, "procs": procs}, None)
        )
    return results


class LayoutTests(unittest.TestCase):
    def test_running_time_matches_nvitop_format(self):
        self.assertEqual(_format_running_time(5), "0:05")
        self.assertEqual(_format_running_time(65), "1:05")
        self.assertEqual(_format_running_time(90061), "25:01:01")
        self.assertEqual(_format_running_time(604800), "7.0 days")
        self.assertEqual(_format_running_time(None), "N/A")

    def test_auto_layout_fits_eight_by_eight_in_215_by_58(self):
        text = render_dashboard(
            fake_results(),
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=215,
            rows=58,
            verbose=False,
            cmd_align="left",
            layout="auto",
            selected_host=0,
            attention_only=False,
        )
        lines = text.splitlines()
        self.assertEqual(len(lines), 58)
        self.assertLessEqual(max(map(len, lines)), 215)
        self.assertIn("10.48.40.90", text)
        self.assertIn("10.48.40.97", text)
        self.assertIn("app/video_temporal/launc", text)
        self.assertIn("25:01:01", text)
        self.assertIn("UTIL", text)
        self.assertIn("VRAM", text)
        self.assertNotIn("#100000", text)
        self.assertIn("OVERVIEW/COMPACT", text)
        self.assertNotIn("HISTORY", text)
        self.assertEqual(lines[1].count("╮"), 2)

    def test_detail_layout_shows_only_selected_host(self):
        text = render_dashboard(
            fake_results(),
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=215,
            rows=58,
            verbose=False,
            cmd_align="left",
            layout="detail",
            selected_host=3,
            attention_only=False,
        )
        self.assertIn("10.48.40.93", text)
        self.assertIn("100030", text)
        self.assertIn("TIME", text)
        self.assertIn("25:01:04", text)
        self.assertNotIn("10.48.40.92", text)
        self.assertNotIn("10.48.40.94", text)
        self.assertLessEqual(max(map(len, text.splitlines())), 215)

    def test_wide_terminal_uses_uniform_two_columns_by_four_rows(self):
        text = render_dashboard(
            fake_results(),
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=319,
            rows=77,
            verbose=False,
            cmd_align="left",
            layout="auto",
            selected_host=0,
            attention_only=False,
        )
        lines = text.splitlines()
        self.assertEqual(lines[1].count("╭─"), 2)
        self.assertEqual(max(map(len, lines)), 319)
        self.assertEqual(len(lines), 77)
        self.assertIn("10.48.40.97", text)
        self.assertIn("OVERVIEW/RICH", text)
        self.assertEqual(text.count("UTIL HISTORY"), 8)
        self.assertEqual(text.count("VRAM HISTORY"), 8)
        self.assertNotIn("trend", text)
        self.assertIn("100┤", text)
        self.assertEqual(lines[1].count("╮"), 2)
        first_history = next(line for line in lines if "UTIL HISTORY" in line)
        self.assertIn("VRAM HISTORY", first_history)
        table_header = next(line for line in lines if line.count("COMMAND") >= 2)
        self.assertEqual(table_header.count("COMMAND"), 2)
        self.assertNotIn("TYPE", table_header)

    def test_history_chart_uses_connected_braille_trace(self):
        chart = _history_chart(
            [10, 25, 70, 40, 90, 60],
            width=32,
            height=7,
            title="UTIL HISTORY",
            latest=60,
            code="92",
            color_on=False,
        )
        braille = [char for line in chart for char in line if 0x2800 <= ord(char) <= 0x28FF]
        self.assertTrue(braille)
        self.assertNotIn("•", "\n".join(chart))

    def test_partial_final_row_keeps_card_width_and_centers(self):
        text = render_dashboard(
            fake_results(hosts=7),
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=319,
            rows=77,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=False,
        )
        lines = text.splitlines()
        last_host_row = next(line for line in lines if "10.48.40.96" in line)
        self.assertEqual(last_host_row.count("╭─"), 1)
        self.assertEqual(len(last_host_row), 319)
        first_host_row = lines[1]
        first_cards = re.findall(r"╭.*?╮", first_host_row)
        last_cards = re.findall(r"╭.*?╮", last_host_row)
        self.assertEqual({len(card) for card in first_cards + last_cards}, {158})
        self.assertTrue(last_host_row.startswith(" "))
        self.assertEqual(max(map(len, lines)), 319)

    def test_sixteen_hosts_fit_as_four_by_four(self):
        text = render_dashboard(
            fake_results(hosts=16),
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=319,
            rows=70,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=False,
        )
        lines = text.splitlines()
        self.assertEqual(lines[1].count("╭─"), 4)
        self.assertIn("10.48.40.105", text)
        self.assertNotIn("page 1/", text)
        self.assertNotIn("UTIL RANGE", text)
        self.assertEqual(text.count("TIME"), 16)
        self.assertEqual(len(lines), 70)
        self.assertEqual(max(map(len, lines)), 319)

    def test_very_wide_terminal_uses_full_host_history(self):
        results = fake_results()
        history = {}
        for _ in range(12):
            _update_history(history, results)
        text = render_dashboard(
            results,
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=400,
            rows=77,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=False,
            history=history,
        )
        self.assertIn("OVERVIEW/RICH", text)
        self.assertEqual(text.count("UTIL HISTORY"), 8)
        self.assertEqual(text.count("VRAM HISTORY"), 8)
        self.assertIn("████", text)
        self.assertEqual(len(text.splitlines()), 77)
        self.assertEqual(max(map(len, text.splitlines())), 400)

    def test_history_is_bounded_and_keyed_by_host_and_gpu(self):
        results = fake_results(hosts=1, gpus_per_host=1)
        history = {}
        for _ in range(5):
            _update_history(history, results, maxlen=3)
        key = _history_key("10.48.40.90 (local)", 0, "util")
        self.assertEqual(len(history[key]), 3)
        host_key = _history_key("10.48.40.90 (local)", -1, "util")
        self.assertEqual(len(history[host_key]), 3)

    def test_attention_layout_reports_all_healthy(self):
        text = render_dashboard(
            fake_results(),
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=215,
            rows=58,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=True,
        )
        self.assertIn("No GPUs currently require attention", text)

    def test_attention_layout_marks_stalled_gpu(self):
        results = fake_results(hosts=1)
        results[0][1]["gpus"][0]["util"] = 0
        text = render_dashboard(
            results,
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=120,
            rows=30,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=True,
        )
        self.assertIn("⚠ idle", text)
        self.assertNotIn("  1 H800", text)

    def test_utilization_colors_run_from_green_idle_to_red_saturated(self):
        self.assertEqual(util_level_code(0), "92")
        self.assertEqual(util_level_code(39.9), "92")
        self.assertEqual(util_level_code(40), "93")
        self.assertEqual(util_level_code(74.9), "93")
        self.assertEqual(util_level_code(75), "91")
        self.assertEqual(util_level_code(100), "91")

    def test_marquee_scrolls_long_text_and_leaves_short_text_alone(self):
        text = "abcdefghijklmnopqrstuvwxyz"
        self.assertEqual(_marquee("short", 10, 123.0), "short")
        self.assertEqual(_marquee(text, 10, 0.0), "abcdefghi…")
        end = _marquee(text, 10, 1000.0 % 1 + 2 + 16 / 6 + 0.5)  # past the scroll
        self.assertEqual(end, "…rstuvwxyz")
        middle = _marquee(text, 10, 2 + 1.0)  # 6 chars into the scroll
        self.assertTrue(middle.startswith("…") and middle.endswith("…"))
        self.assertEqual(len(middle), 10)
        self.assertEqual(_marquee(text, 10, 0.0, "right"), "…rstuvwxyz")

    def test_rows_of_a_column_scroll_on_one_schedule(self):
        long_text = "x" * 40
        short_text = "y" * 25
        # While the long row is still scrolling, the shorter row has already
        # reached its own tail and waits there instead of restarting early.
        clock = 2 + 20 / 6  # 20 chars into a 30-char scroll (width 10)
        self.assertTrue(_marquee(long_text, 10, clock, span=40).startswith("…"))
        self.assertEqual(_marquee(short_text, 10, clock, span=40), "…" + "y" * 9)
        self.assertEqual(_marquee(short_text, 10, 0.0, span=40), "y" * 9 + "…")

    def test_full_command_is_never_abbreviated_and_long_ones_scroll(self):
        results = fake_results(hosts=1)
        command = results[0][1]["procs"][0]["cmdline"]
        kwargs = dict(
            color_on=False, show_procs=True, cmd_width=0, rows=30, verbose=False,
            cmd_align="left", layout="overview", selected_host=0, attention_only=False,
        )
        wide = render_dashboard(results, cols=200, **kwargs)
        self.assertIn("launch.py --fname /very/long/run/name/that/must/not/wrap", wide)
        self.assertNotIn("…/", wide)
        narrow_start = render_dashboard(results, cols=100, clock=0.0, **kwargs)
        narrow_later = render_dashboard(results, cols=100, clock=6.0, **kwargs)
        self.assertNotEqual(narrow_start, narrow_later)
        self.assertEqual(
            len({len(line) for line in narrow_start.splitlines()[1:-2] if line}), 1
        )
        self.assertIn("…", narrow_start)

    def test_type_column_only_when_gpu_models_are_mixed(self):
        results = fake_results(hosts=1)
        kwargs = dict(
            color_on=False, show_procs=True, cmd_width=0, cols=120, rows=30, verbose=False,
            cmd_align="left", layout="overview", selected_host=0, attention_only=False,
        )
        self.assertNotIn("TYPE", render_dashboard(results, **kwargs))
        results[0][1]["gpus"][3]["name"] = "NVIDIA A100"
        self.assertIn("TYPE", render_dashboard(results, **kwargs))

    def test_wide_card_shows_command_once_then_ditto_for_same_job(self):
        results = fake_results(hosts=1)
        text = render_dashboard(
            results,
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=200,
            rows=30,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=False,
        )
        rows = [line for line in text.splitlines() if re.match(r"│\s+\d+\s+[█░]", line)]
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum("launch.py --fname" in row for row in rows), 1)
        self.assertEqual(sum(row.rstrip("│ ").endswith('"') for row in rows), 7)
        self.assertNotIn("GPU 0-7", text)

    def test_each_gpu_row_carries_its_own_job_and_time(self):
        results = fake_results(hosts=1)
        first = "/x/olmes_dev.py score --checkpoint runs/prism-P1-TN-s1729-v1/s.pt"
        for proc in results[0][1]["procs"]:
            even = proc["gpu_index"] % 2 == 0
            proc["cmdline"] = first if even else first.replace("s1729", "s271828")
            proc["elapsed"] = 125 if even else 90061
        text = render_dashboard(
            results,
            color_on=False,
            show_procs=True,
            cmd_width=0,
            cols=200,
            rows=30,
            verbose=False,
            cmd_align="left",
            layout="overview",
            selected_host=0,
            attention_only=False,
        )
        rows = {int(line.split()[1]): line for line in text.splitlines() if re.match(r"│\s+\d+\s+[█░]", line)}
        self.assertIn("/x/olmes_dev.py score --checkpoint runs/prism-P1-TN-s1729-v1/s.pt", rows[0])
        self.assertIn("2:05", rows[0])
        self.assertIn("/x/olmes_dev.py score --checkpoint runs/prism-P1-TN-s271828-v1/s.pt", rows[1])
        self.assertIn("25:01:01", rows[1])
        self.assertNotIn("AVG  UTIL", text)

    def test_tall_windows_keep_cards_balanced_and_footer_in_place(self):
        results = fake_results(hosts=4)
        results[1][1]["procs"] = []
        kwargs = dict(
            color_on=False, show_procs=True, cmd_width=0, verbose=False, cmd_align="left",
            layout="overview", selected_host=0, attention_only=False,
        )
        text = render_dashboard(results, cols=200, rows=70, **kwargs)
        lines = text.splitlines()
        self.assertEqual(len(lines), 70)
        self.assertIn("all hosts", lines[-1])
        # A chart is never taller than the 8-row GPU table beside it.
        card_end = next(i for i, line in enumerate(lines) if line.startswith("╰"))
        plot_rows = [line for line in lines[1:card_end] if "┤" in line]
        self.assertLessEqual(len(plot_rows), 8)
        self.assertGreaterEqual(len(plot_rows), 3)
        # No card interior has a run of blank rows.
        run = longest = 0
        for line in lines:
            run = run + 1 if re.fullmatch(r"│\s+│.*", line) and not re.search(r"\S", line.split("│")[1]) else 0
            longest = max(longest, run)
        self.assertLessEqual(longest, 1)

    def test_every_size_fits_the_terminal(self):
        for cols in (80, 100, 120, 160, 215, 319):
            for rows in (24, 40, 58):
                with self.subTest(cols=cols, rows=rows):
                    text = render_dashboard(
                        fake_results(hosts=4),
                        color_on=False,
                        show_procs=True,
                        cmd_width=0,
                        cols=cols,
                        rows=rows,
                        verbose=False,
                        cmd_align="left",
                        layout="overview",
                        selected_host=0,
                        attention_only=False,
                    )
                    lines = text.splitlines()
                    self.assertLessEqual(len(lines), rows)
                    self.assertLessEqual(max(map(len, lines)), cols)
                    if cols >= 100:
                        self.assertIn("TIME", text)
                    self.assertIn("TEMP", text)
                    self.assertIn("PWR", text)


def wait_until(condition, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


class StreamTests(unittest.TestCase):
    def streams(self, script, stale_after=0.0):
        streams = ProbeStreams(
            ["h1"],
            0.5,
            argv_for=lambda host, local: [sys.executable, "-c", script],
            stale_after=stale_after,
        )
        self.addCleanup(streams.stop)
        streams.start()
        return streams

    def test_streaming_probe_feeds_latest_sample_without_polling(self):
        script = (
            "import time\nfor i in range(1000):\n"
            "    print('{\"gpus\":[],\"procs\":[],\"n\":%d}' % i, flush=True)\n"
            "    time.sleep(0.05)\n"
        )
        streams = self.streams(script)
        self.assertTrue(wait_until(lambda: streams.has_data()))
        label, payload, error = streams.snapshot()[0]
        self.assertEqual((label, error), ("h1", None))
        self.assertEqual(len(streams.drain()), 1)
        self.assertEqual(streams.drain(), [])  # nothing new until the next line
        self.assertTrue(wait_until(lambda: len(streams.drain()) == 1))

    def test_probe_that_prints_once_is_rerun_every_interval(self):
        script = "print('{\"gpus\":[],\"procs\":[]}')"
        streams = self.streams(script)
        self.assertTrue(wait_until(lambda: streams._hosts[0]["seq"] >= 2))

    def test_failing_probe_reports_its_message(self):
        script = "import sys; print('probe not found', file=sys.stderr); sys.exit(127)"
        streams = self.streams(script)
        self.assertTrue(
            wait_until(lambda: streams.snapshot()[0][2] == "probe not found")
        )
        self.assertIsNone(streams.snapshot()[0][1])

    def test_silent_probe_goes_stale(self):
        script = "import time; print('{\"gpus\":[],\"procs\":[]}', flush=True); time.sleep(60)"
        streams = self.streams(script, stale_after=0.3)
        self.assertTrue(wait_until(lambda: streams.has_data()))
        self.assertTrue(
            wait_until(lambda: (streams.snapshot()[0][2] or "").startswith("no data for"))
        )


if __name__ == "__main__":
    unittest.main()
