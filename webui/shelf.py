"""Native drag hand-off chip: finishes a drag that started in the browser.

Why this exists: a web page cannot hand a real file to another macOS app.
Chrome strips ``file://`` URLs from the drag pasteboard (they arrive as
``about:blank#blocked``) and its ``DownloadURL`` drag-out promises are never
fulfilled on current Chrome/macOS — a drop into CapCut, or even Finder,
lands nothing. Verified empirically with a native drop-target inspector;
see the PR discussion for the pasteboard dumps.

So the page calls ``POST /api/shelf`` when a card drag ends outside the
browser window, and the server spawns this script. It puts a real
``file://`` URL on a real ``NSDraggingSession`` — byte-for-byte what a drag
from Finder looks like, which CapCut (and everything else) accepts.

Two modes, decided at runtime:

* **auto** — if this process may post mouse events (macOS Accessibility /
  "Input Monitoring for posting", checked with ``CGPreflightPostEventAccess``),
  a tiny dot appears at the release point, drags itself out and back with a
  synthetic mouse, and drops. The user's gesture "drag from Brolly into
  CapCut" simply works, with a ~1s finish. If the receiving app refuses the
  drop, fall through to chip mode so the gesture is never lost.
* **chip** — a small floating chip appears at the release point; one short
  manual drag from it into CapCut finishes the hand-off. No permissions
  needed.

Environment contract (set by /api/shelf):
  SHELF_FILE   absolute path to the clip (already validated by the server)
  SHELF_X/Y    screen point, top-left origin, where the user released
  SHELF_LABEL  text shown on the chip (defaults to the file name)
  SHELF_AUTO   "0" to never attempt the automatic finish (default: attempt
               when the process is trusted to post events)

The process exits after a successful drop, when its chip is dismissed, or
after a 2-minute expiry — the server also terminates it when a newer drag
replaces it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBackingStoreBuffered,
    NSBezierPath,
    NSButton,
    NSColor,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSStatusWindowLevel,
    NSTextField,
    NSView,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
    NSWorkspace,
)
from Foundation import NSObject, NSTimer, NSURL
from PyObjCTools import AppHelper
import Quartz

FILE = os.environ["SHELF_FILE"]
DROP_X = float(os.environ["SHELF_X"])
DROP_Y = float(os.environ["SHELF_Y"])
LABEL = os.environ.get("SHELF_LABEL") or os.path.basename(FILE)
AUTO_OK = os.environ.get("SHELF_AUTO", "1") != "0"

CHIP_W, CHIP_H = 224, 56
DOT_R = 14  # half-size of the auto-mode dot window
EXPIRE_SECONDS = 120

# Finder-equivalent source mask: Copy | Link | Generic | Move. Some drop
# targets (CapCut's media panel among them) only light up when the mask is
# this broad, matching what Finder offers.
SOURCE_MASK = 1 | 2 | 4 | 16


def log(**kv):
    print(json.dumps(kv), flush=True)


def _flip_y(top_y: float, height: float) -> float:
    """Convert a top-left-origin screen Y (CGEvent / AX space) to the Cocoa
    bottom-left-origin Y of a window of the given height. The primary screen
    (screens()[0]) defines the global coordinate flip, NOT mainScreen(),
    which is whichever screen currently has key focus."""
    primary = NSScreen.screens()[0].frame()
    return primary.size.height - top_y - height


def _post_mouse(kind, x, y, click_state=0):
    ev = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
    if click_state:
        Quartz.CGEventSetIntegerValueField(
            ev, Quartz.kCGMouseEventClickState, click_state
        )
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def _activate_app_under_release_point() -> bool:
    """Bring the app the user dropped onto to the front, and report whether
    any normal window was under the release point at all.

    Two facts drive this (both verified against CapCut):

    * A drop is refused unless the receiving app is active — the identical
      drop at the identical point succeeds frontmost and fails background.
      The user's gesture named their target, so activate it. That also
      leaves the editor focused after the clip lands, where the user is
      headed anyway.
    * When the user releases over empty desktop — or over an app living in
      another macOS Space, like a full-screen CapCut — there is NO normal
      window under the point in the current Space. An automatic drop there
      would land on the wrong thing, so the caller must fall back to the
      visible chip (which joins all Spaces, so it can follow the user to
      the full-screen app).

    Window owner pid/bounds/layer need no extra permission (only window
    *titles* are gated behind screen recording). The list is front-to-back;
    layer 0 keeps it to normal windows — our own floating dot/chip and
    things like the Dock live on higher layers and are skipped."""
    wins = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    for w in wins or []:
        if w.get("kCGWindowLayer", 1) != 0:
            continue
        b = w.get("kCGWindowBounds") or {}
        if not (
            b.get("X", 1e9) <= DROP_X <= b.get("X", 0) + b.get("Width", 0)
            and b.get("Y", 1e9) <= DROP_Y <= b.get("Y", 0) + b.get("Height", 0)
        ):
            continue
        pid = w.get("kCGWindowOwnerPID")
        if pid and pid != os.getpid():
            from AppKit import NSRunningApplication

            target = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            if target is not None and not target.isActive():
                target.activateWithOptions_(0)
                log(event="activated-target", pid=pid)
        return True
    return False


class HandoffView(NSView):
    """The drag surface. A mouse press-and-move on it begins a native drag
    session carrying the real file URL. Shared by both the auto-mode dot and
    the visible chip."""

    def initWithFrame_(self, frame):
        self = objc.super(HandoffView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._armed = False
        self.on_session_began = None  # callables injected by the controller
        self.on_session_ended = None
        return self

    def mouseDown_(self, event):
        self._armed = True

    def mouseDragged_(self, event):
        if not self._armed:
            return
        self._armed = False
        url = NSURL.fileURLWithPath_(FILE)
        from AppKit import NSDraggingItem

        item = NSDraggingItem.alloc().initWithPasteboardWriter_(url)
        icon = NSWorkspace.sharedWorkspace().iconForFile_(FILE)
        pt = self.convertPoint_fromView_(event.locationInWindow(), None)
        item.setDraggingFrame_contents_(NSMakeRect(pt.x - 24, pt.y - 24, 48, 48), icon)
        self.beginDraggingSessionWithItems_event_source_([item], event, self)
        log(event="session-began")
        if self.on_session_began:
            self.on_session_began()

    # --- NSDraggingSource ---
    def draggingSession_sourceOperationMaskForDraggingContext_(self, session, ctx):
        return SOURCE_MASK

    def draggingSession_endedAtPoint_operation_(self, session, point, operation):
        log(event="session-ended", operation=int(operation))
        if self.on_session_ended:
            self.on_session_ended(int(operation))


class DotView(HandoffView):
    """Auto mode: a small dot marking where the user's drag landed while the
    synthetic mouse finishes the drop."""

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(self.bounds())
        NSColor.colorWithCalibratedRed_green_blue_alpha_(0.16, 0.55, 0.36, 0.95).set()
        NSBezierPath.bezierPathWithOvalInRect_(
            NSMakeRect(4, 4, DOT_R * 2 - 8, DOT_R * 2 - 8)
        ).fill()


class ChipView(HandoffView):
    """Chip mode: a labeled pill the user drags into the target app."""

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(self.bounds())
        NSColor.colorWithCalibratedWhite_alpha_(0.11, 0.97).set()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(0, 0, CHIP_W, CHIP_H), 14, 14
        ).fill()
        NSColor.colorWithCalibratedRed_green_blue_alpha_(0.16, 0.55, 0.36, 1.0).set()
        p = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(0.5, 0.5, CHIP_W - 1, CHIP_H - 1), 14, 14
        )
        p.setLineWidth_(1)
        p.stroke()


class Controller(NSObject):
    """Owns the windows and the mode flow: try auto, fall back to chip."""

    def init(self):
        self = objc.super(Controller, self).init()
        if self is None:
            return None
        self.window = None
        self.auto_tried = False
        self.session_began = threading.Event()
        return self

    # ---- windows ----

    @objc.python_method
    def _panel(self, frame_topleft, view):
        x, top, w, h = frame_topleft
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, _flip_y(top, h), w, h),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        # Follow the user across Spaces: if they released over the desktop
        # because the target (e.g. CapCut) lives in its own full-screen
        # Space, the chip must still be there after they swipe over to it.
        # 1 << 0 CanJoinAllSpaces, 1 << 8 FullScreenAuxiliary.
        panel.setCollectionBehavior_((1 << 0) | (1 << 8))
        view.setFrame_(NSMakeRect(0, 0, w, h))
        panel.setContentView_(view)
        view.on_session_began = self.session_began.set
        view.on_session_ended = self.sessionEnded_
        return panel

    def showDot(self):
        view = DotView.alloc().initWithFrame_(NSMakeRect(0, 0, DOT_R * 2, DOT_R * 2))
        self.window = self._panel(
            (DROP_X - DOT_R, DROP_Y - DOT_R, DOT_R * 2, DOT_R * 2), view
        )
        self.window.orderFrontRegardless()
        log(event="dot-shown", x=DROP_X, y=DROP_Y)

    def showChip(self):
        if self.window is not None:
            self.window.orderOut_(None)
        view = ChipView.alloc().initWithFrame_(NSMakeRect(0, 0, CHIP_W, CHIP_H))

        name = NSTextField.labelWithString_(
            LABEL if len(LABEL) <= 24 else LABEL[:23] + "…"
        )
        name.setFont_(NSFont.boldSystemFontOfSize_(13))
        name.setTextColor_(NSColor.whiteColor())
        name.setFrame_(NSMakeRect(14, CHIP_H - 26, CHIP_W - 44, 18))
        view.addSubview_(name)

        hint = NSTextField.labelWithString_("drag me into CapCut")
        hint.setFont_(NSFont.systemFontOfSize_(11))
        hint.setTextColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.55))
        hint.setFrame_(NSMakeRect(14, 8, CHIP_W - 44, 16))
        view.addSubview_(hint)

        close = NSButton.alloc().initWithFrame_(NSMakeRect(CHIP_W - 26, CHIP_H - 26, 18, 18))
        close.setTitle_("✕")
        close.setBordered_(False)
        close.setTarget_(self)
        close.setAction_("quit:")
        view.addSubview_(close)

        # Sit the chip just above-left of the release point so the cursor
        # (still at the release point) is not covering it.
        self.window = self._panel(
            (DROP_X - CHIP_W / 2, DROP_Y - CHIP_H - 14, CHIP_W, CHIP_H), view
        )
        self.window.orderFrontRegardless()
        log(event="chip-shown", x=DROP_X, y=DROP_Y)

    # ---- flow ----

    def start(self):
        trusted = bool(Quartz.CGPreflightPostEventAccess())
        target_visible = _activate_app_under_release_point()
        log(event="start", auto_env=AUTO_OK, trusted=trusted, target=target_visible)
        if AUTO_OK and trusted and target_visible:
            self.auto_tried = True
            self.showDot()
            threading.Thread(target=self._robotFinish, daemon=True).start()
        else:
            if AUTO_OK and not trusted:
                self._maybePromptForEventAccess()
            self.showChip()
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            EXPIRE_SECONDS, self, "expire:", None, False
        )

    def _maybePromptForEventAccess(self):
        """Ask macOS (once ever) to list Brolly under Privacy & Security ->
        Accessibility, so the user can flip the switch that unlocks the
        automatic finish. The marker file keeps this to a single prompt."""
        marker = os.path.join(
            os.path.expanduser(os.environ.get("BROLL_DATA", "~/.sentrysearch")),
            "shelf_ax_prompted",
        )
        try:
            if os.path.exists(marker):
                return
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            with open(marker, "w") as f:
                f.write("prompted\n")
            Quartz.CGRequestPostEventAccess()
            log(event="ax-prompted")
        except OSError:
            pass

    def _robotFinish(self):
        """Synthetic-mouse completion of the user's gesture: press on the dot
        at the release point, pull out, come back, and drop. Runs on a worker
        thread; only posts CGEvents (thread-safe) and defers UI to the main
        thread. The out-and-back with a settle-wiggle is deliberate — CapCut's
        media grid wants a real dragging cadence before it accepts (verified:
        a straight fast in-drop is refused, this path is accepted)."""
        time.sleep(0.35)  # let the dot land and the target app finish activating
        x, y = DROP_X, DROP_Y
        _post_mouse(Quartz.kCGEventMouseMoved, x, y)
        time.sleep(0.05)
        _post_mouse(Quartz.kCGEventLeftMouseDown, x, y, click_state=1)
        time.sleep(0.12)
        # Small pulls until the view's drag threshold begins the session.
        for i in range(1, 7):
            _post_mouse(Quartz.kCGEventLeftMouseDragged, x, y - i * 6)
            time.sleep(0.03)
            if self.session_began.is_set():
                break
        if not self.session_began.wait(timeout=1.0):
            log(event="auto-no-session")
            _post_mouse(Quartz.kCGEventLeftMouseUp, x, y, click_state=1)
            AppHelper.callAfter(self.showChip)
            return
        # The session owns the drag now; hide our dot so the drop lands on
        # the app underneath the release point.
        AppHelper.callAfter(self.window.orderOut_, None)
        steps = 10
        for i in range(1, steps + 1):
            t = i / steps
            _post_mouse(Quartz.kCGEventLeftMouseDragged, x, y - 60 + t * 60, 0)
            time.sleep(0.025)
        for dx in (6, -6, 4, -4, 0):
            _post_mouse(Quartz.kCGEventLeftMouseDragged, x + dx, y)
            time.sleep(0.09)
        time.sleep(0.35)
        _post_mouse(Quartz.kCGEventLeftMouseUp, x, y, click_state=1)
        # session-ended fires on the main thread and decides what's next.

    def sessionEnded_(self, operation):
        if operation != 0:
            log(event="handoff-complete", operation=operation)
            AppHelper.callAfter(self._quit)
        elif self.auto_tried:
            # The app under the release point refused the synthetic drop —
            # give the user the manual chip instead of losing the gesture.
            self.auto_tried = False
            AppHelper.callAfter(self.showChip)
        # chip-mode refusal: keep the chip so the user can try again.

    def _quit(self):
        NSApplication.sharedApplication().terminate_(None)

    def quit_(self, sender):
        self._quit()

    def expire_(self, timer):
        log(event="expired")
        self._quit()

    def startTimer_(self, timer):
        self.start()


def main():
    if not os.path.exists(FILE):
        log(event="error", error="file does not exist", file=FILE)
        sys.exit(1)
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    controller = Controller.alloc().init()
    controller.retain()  # keep alive for the app's lifetime
    # Defer to the runloop so windows/timers attach to a running app.
    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        0.0, controller, "startTimer:", None, False
    )
    app.run()


if __name__ == "__main__":
    main()
