"""SignBridge web app: a phone- and PC-friendly interface served from the laptop.

The browser (phone or PC) opens its own camera and runs MediaPipe Holistic
itself; only the landmark numbers are sent to the laptop, which runs the
trained models and answers with the recognized signs. See
:mod:`sign_bridge.web.server` for the routes and :mod:`sign_bridge.web.engine`
for the model side.
"""
