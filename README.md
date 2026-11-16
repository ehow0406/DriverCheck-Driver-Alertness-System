# DriverCheck: A Driver Alertness Monitoring System
DriverCheck is a prototype program designed to detect if a driver is unable to continue driving.

## How Does It Work?
DriverCheck uses Python packages OpenCV and PyTorch in order to build a custom neural network and to gain access to a user camera or video in order to track and detect facial features that fit the description of drowsiness.

## How To Run DriverCheck
- The preview runs through XWayland (xcb), driverCheck/__init__.py sets this up automatically for you.
- On a Wayland desktop, the bundled Qt needs a system font directory. The font finds Deja Vu fonts, so if the font warning returns on another machine, installing dejavu-sans-fonts is the fix.
- Your user may need to be in the video group if the camera isn't needed.