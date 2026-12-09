"""
Referee whistles -> stoppages, while the video is processed.

  * finds the whistles in the audio (whistle_timestamps.py),
  * remembers what each frame looked like (ball, player down, contact),
  * categorizes each stoppage once enough video after it has been seen (stoppage.py),
  * draws a STOPPAGE banner on the video, and writes the CSV at the end.
"""
import cv2

import config as cfg
import stoppage
import whistle_timestamps


class StoppageTracker:
    def __init__(self, source, fps, csv_path):
        self.fps = fps
        self.csv_path = csv_path
        self.whistles = []        # detected whistles; each gets category / confidence / evidence
        self.frame_ctx = []       # per-frame cues (ball, player down, contact) used to categorize them
        self.frame_size = [0, 0]  # width, height of the video frames, filled in while processing

        skipped = False
        try:
            self.whistles = whistle_timestamps.detect_whistles(
                whistle_timestamps.extract_audio(source, cfg.WHISTLE_SR), cfg.WHISTLE_SR)
        except SystemExit as exc:                         # no audio track, or ffmpeg missing
            skipped = True
            reason = (str(exc).splitlines() or ["no audio"])[0]
            print(f"Whistle detection skipped: {reason}")
        for n, w in enumerate(self.whistles, 1):
            w.update(frames=0, ref_frames=0, classified=False)
            print(f"Whistle #{n}: {whistle_timestamps.fmt(w['start'])} -> {whistle_timestamps.fmt(w['end'])}")
        if not self.whistles and not skipped:
            print("No whistles found in the audio.")

    # ------------------------------------------------------------------ per frame
    def process_frame(self, frame, idx, ball_xy, ball_state, fallen_boxes, team_boxes, ref_in_frame):
        """Remember this frame's cues, categorize any whistle that is ready, draw the banner."""
        self.frame_ctx.append({"t": idx / self.fps, "ball": ball_xy,
                               "ball_pred": ball_state["xy"] if ball_state["status"] == "predicted" else None,
                               "ball_exit": ball_state["exit"],
                               "fallen": stoppage.count_fallen(fallen_boxes, ball_xy),
                               "contacts": stoppage.count_contacts(team_boxes, ball_xy)})
        return self._update(frame, idx / self.fps, ref_in_frame)

    def _classify(self, n):
        w = self.whistles[n]
        w.update(stoppage.classify_stoppage(n, self.whistles, self.frame_ctx, self.fps, tuple(self.frame_size)))
        w["classified"] = True

    def _update(self, frame, t_now, ref_in_frame):
        """Note whether a referee is on screen while a whistle sounds, categorize each stoppage as
        soon as enough video after it has been seen, and draw the STOPPAGE banner."""
        self.frame_size[0], self.frame_size[1] = frame.shape[1], frame.shape[0]
        active = None
        for n, w in enumerate(self.whistles):
            if w["start"] <= t_now <= w["end"]:
                w["frames"] += 1
                w["ref_frames"] += int(ref_in_frame)
            if not w["classified"] and t_now >= w["start"] + stoppage.POST_S:
                self._classify(n)
            if w["start"] <= t_now <= max(w["end"], w["start"] + cfg.WHISTLE_BANNER_S):
                active = n
        if active is None:
            return frame
        return self._draw_banner(frame, active)

    def _draw_banner(self, frame, n):
        w = self.whistles[n]
        lines = [f"WHISTLE #{n + 1}  -  STOPPAGE"]
        if w["classified"]:
            lines.append(f"{w['category']}  [{w['confidence']} confidence]")
        font, scale, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 10
        sizes = [cv2.getTextSize(s, font, scale, 2)[0] for s in lines]
        bw, bh = max(s[0] for s in sizes) + 2 * pad, sum(s[1] + 10 for s in sizes) + pad
        x0, y0 = max((frame.shape[1] - bw) // 2, 0), 12
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), (0, 0, 200), -1)
        frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
        y = y0 + pad + sizes[0][1]
        for text, (tw, th) in zip(lines, sizes):
            cv2.putText(frame, text, (x0 + pad, y), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
            y += th + 10
        return frame

    # ------------------------------------------------------------------------ end
    def finish(self):
        """Categorize any whistle left over at the end of the video, save the CSV, print the list."""
        if not self.whistles:
            return
        for n, w in enumerate(self.whistles):
            if not w["classified"]:                       # a whistle near the end of the video
                self._classify(n)
            w["referee_on_screen_pct"] = round(100.0 * w["ref_frames"] / w["frames"]) if w["frames"] else ""
        whistle_timestamps.write_csv(self.csv_path, self.whistles)
        print(f"\nStoppages ({len(self.whistles)} whistles) saved to {self.csv_path}:")
        for n, w in enumerate(self.whistles, 1):
            print(f"  #{n} {whistle_timestamps.fmt(w['start'])}  {w['category']} [{w['confidence']}] - {w['evidence']}")
