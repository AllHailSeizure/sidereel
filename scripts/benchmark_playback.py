"""Measure request-to-paint latency in the real offscreen Qt player.

From the repository root, with the package installed:
    QT_QPA_PLATFORM=offscreen python scripts/benchmark_playback.py /tmp/flyby.sidereel

Builds flyby-worlds once if the recording does not exist. Reuse that file on
base and branch, sequentially on the same machine. Each condition discards
eight warmups and reports 40 requests. These are Linux offscreen latencies,
not display latency or sustained FPS. No event-loop timers drive the player.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QApplication

from sidereel.experiment_file import build_experiment, load_experiment
from sidereel.playback.player_window import PlayerShell


def main():
    path = Path(sys.argv[1])
    if not path.exists():
        path.write_text(json.dumps(build_experiment(load_experiment('experiments/flyby-worlds.json'))))
    app = QApplication([])
    w = PlayerShell(path)
    w.timer.stop()
    w.resize(1280, 860)
    w.show()
    app.processEvents()
    # processEvents flushes draw_idle and the resulting Qt paint events; record paints.
    painted = []
    for _, _, canvas in w.world_canvases:
        original = canvas.paintEvent
        def paint(event, original=original):
            original(event)
            painted.append(time.perf_counter())
        canvas.paintEvent = paint
    for count in (1, 4):
        w.panel_worlds = list(range(count))
        w._redraw()
        app.processEvents()
        for action in ('playback', 'scrub'):
            values = []
            for i in range(48):
                w.player.seek(w.player.interval()[0])
                w._redraw()
                app.processEvents()
                painted.clear()
                start = time.perf_counter()
                if action == 'playback':
                    w.player.paused = False
                    w._tick()
                    w.player.paused = True
                else:
                    w.state_slider.setValue(1 + i % (w.state_slider.maximum() or 1))
                app.processEvents()
                app.processEvents()
                if not painted:
                    raise RuntimeError('No world canvas paint')
                if i >= 8:
                    values.append((max(painted) - start) * 1000)
            print(count, action, 'median/p95 (ms)', np.percentile(values, [50, 95]), flush=True)
    w.close()


if __name__ == '__main__':
    main()
