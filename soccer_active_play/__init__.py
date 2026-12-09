"""Soccer Active Play: detect/track players + ball and highlight players near the ball.

Pipeline (two stages so the radius can be changed without re-running detection):
  analyze : detect -> camera-motion estimate -> track players & ball -> ground-scale calibration -> analysis file
  render  : analysis file + radius (yards) -> highlighted video / CSV
"""
__version__ = "0.1.0"
