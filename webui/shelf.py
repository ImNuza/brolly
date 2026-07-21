"""Native drag hand-off card: finishes a drag that started in the browser.

Why this exists: a web page cannot hand a real file to another macOS app.
Chrome strips ``file://`` URLs from the drag pasteboard (they arrive as
``about:blank#blocked``) and its ``DownloadURL`` drag-out promises are never
fulfilled on current Chrome/macOS; a drop into CapCut, or even Finder,
lands nothing. Verified empirically with a native drop-target inspector;
see the PR discussion for the pasteboard dumps.

So the page calls ``POST /api/shelf`` when a card drag ends off the Brolly
page, and the server spawns this script. It puts one or more real
``file://`` URLs on a single ``NSDraggingSession``, byte-for-byte what a drag
from Finder looks like, which CapCut (and everything else) accepts.

Two modes, decided at runtime:

* **auto**, if this process may post mouse events (macOS Accessibility,
  checked with ``CGPreflightPostEventAccess``) AND the window under the
  release point belongs to a known video editor, a tiny dot appears at the
  release point and a synthetic mouse drags the clips in and drops them, the
  whole set riding one session. The gesture "drag from Brolly into CapCut"
  simply works, ~1s. The editor
  allowlist is a safety gate: the robot must never auto-drop into an
  arbitrary app (a Finder Move could relocate the original; Mail/Slack could
  attach or send it), so anything not on the list falls back to the card.
* **card**, a small floating card appears at the release point; one short
  manual drag from it finishes the hand-off for the whole set. No permissions
  needed, and it works into any app the user chooses.

Environment contract (set by /api/shelf):
  SHELF_FILES  JSON array of absolute clip paths (already validated by the
               server), e.g. ["/vol/a.mp4", "/vol/b.mp4"]. When it parses to
               a non-empty array this is the set handed off and it WINS over
               SHELF_FILE; one ``NSDraggingSession`` carries every path, and
               the drag image stacks their icons. Non-string entries are
               ignored; order is preserved.
  SHELF_FILE   absolute path to a single clip: the backward-compatible
               1-element form the server may still send for single-clip
               drags. Used only when SHELF_FILES is absent, empty, malformed
               JSON, a non-list, or has no string entries. If neither yields
               a usable path the process logs event="error" and exits 1.
  SHELF_X/Y    screen point, top-left origin, where the user released (the
               server reads the OS cursor, so this is right even when the
               browser's own coordinates are not, e.g. across two displays
               with different pixel densities)
  SHELF_LABEL  text shown on the card. Overrides the default, which is the
               sole clip's file name for one file, or "N clips" (e.g.
               "4 clips") for several.
  SHELF_AUTO   "0" to never attempt the automatic finish (default: attempt
               when the process is trusted to post events)

The process exits after a successful drop, when its card is dismissed, or
after a 5-minute expiry; the server also terminates it when a newer drag
replaces it, and on server shutdown.
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
import time

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSAttributedString,
    NSBackingStoreBuffered,
    NSBezierPath,
    NSButton,
    NSColor,
    NSFont,
    NSForegroundColorAttributeName,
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


def _parse_files(files_env: str | None, file_env: str | None) -> list[str]:
    """Resolve the ordered list of absolute paths to hand off.

    SHELF_FILES (a JSON array) wins whenever it parses to a list with at least
    one string entry; that is the multi-clip contract. SHELF_FILE is the older
    single-clip form, kept so the server can keep sending one bare path for a
    lone clip. It is the fallback, used when SHELF_FILES is absent, malformed
    JSON, an empty array, a non-list, or a list with no string entries. Kept a
    pure function (no env reads, no logging) so the precedence is unit-testable
    without AppKit; an empty return is the signal ``main`` turns into a logged
    error and a non-zero exit."""
    if files_env:
        try:
            parsed = json.loads(files_env)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, list):
            paths = [p for p in parsed if isinstance(p, str) and p]
            if paths:
                return paths
    if file_env:
        return [file_env]
    return []


def _derive_label(files: list[str], explicit: str | None) -> str:
    """Text for the card. An explicit SHELF_LABEL always wins. Otherwise a
    single clip shows its file name and a multi-clip set shows "N clips", so
    the card stays readable no matter how many rode along."""
    if explicit:
        return explicit
    if len(files) == 1:
        return os.path.basename(files[0])
    return f"{len(files)} clips"


FILES = _parse_files(os.environ.get("SHELF_FILES"), os.environ.get("SHELF_FILE"))
DROP_X = float(os.environ["SHELF_X"])
DROP_Y = float(os.environ["SHELF_Y"])
LABEL = _derive_label(FILES, os.environ.get("SHELF_LABEL"))
AUTO_OK = os.environ.get("SHELF_AUTO", "1") != "0"

CHIP_W, CHIP_H = 224, 56
DOT_R = 14  # half-size of the auto-mode dot window
EXPIRE_SECONDS = 300  # matches the documented cross-Space "the card waits" flow
STACK_OFFSET = 6  # per-clip drag-image shift for a multi-clip stack; see _stack_offset

# Brolly's brand accent (#ff6a2b), so the native dot/card read as part of the
# app the clip was dragged from rather than a stray OS element. Also avoids
# green, which would falsely imply "done" while the drop is still pending.
ACCENT = (1.0, 0.416, 0.169)
# The app's --bg-2, so the card sits on Brolly's own surface colour.
CARD_BG = (0.075, 0.078, 0.094)

# Copy | Link | Generic. Deliberately WITHOUT Move (16): a Move drop into a
# same-volume Finder window would relocate the user's ORIGINAL footage off its
# indexed path (and break the index). Editors negotiate Copy, so excluding
# Move costs nothing and makes the original impossible to move by accident.
SOURCE_MASK = 1 | 2 | 4

# Apps whose media/import panels safely COPY a dropped file. The robot only
# auto-completes a drop into one of these (matched as a substring of the
# window owner name); everything else falls back to the manual card so the
# synthetic mouse never acts destructively on the user's behalf.
EDITOR_ALLOWLIST = (
    "CapCut",
    "Premiere",
    "After Effects",
    "Media Encoder",
    "DaVinci Resolve",
    "Final Cut",
    "Motion",
    "Compressor",
    "Photoshop",
    "Illustrator",
    "Audition",
)


def log(**kv):
    print(json.dumps(kv), flush=True)


def _post_mouse(kind, x, y, click_state=0):
    ev = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
    if click_state:
        Quartz.CGEventSetIntegerValueField(
            ev, Quartz.kCGMouseEventClickState, click_state
        )
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def _primary_height() -> float:
    screens = NSScreen.screens()
    return screens[0].frame().size.height if screens else 0.0


def _flip_y(top_y: float, height: float) -> float:
    """Convert a top-left-origin screen Y (CGEvent / AX space) to the Cocoa
    bottom-left-origin Y of a window of the given height. The primary screen
    (screens()[0]) defines the global coordinate flip, NOT mainScreen(),
    which is whichever screen currently has key focus."""
    return _primary_height() - top_y - height


def _visible_frame_topleft():
    """Visible frame (excludes menu bar / Dock) of the screen under the
    release point, in top-left-origin coords, as (x, top, w, h). Falls back
    to the primary screen; tolerates all displays being asleep/detached."""
    screens = NSScreen.screens()
    if not screens:
        return (0.0, 0.0, 1024.0, 768.0)
    primary_h = screens[0].frame().size.height
    chosen = screens[0]
    for s in screens:
        f = s.frame()
        top = primary_h - (f.origin.y + f.size.height)
        if (
            f.origin.x <= DROP_X <= f.origin.x + f.size.width
            and top <= DROP_Y <= top + f.size.height
        ):
            chosen = s
            break
    vf = chosen.visibleFrame()
    vtop = primary_h - (vf.origin.y + vf.size.height)
    return (vf.origin.x, vtop, vf.size.width, vf.size.height)


def _clamp_topleft(x, top, w, h):
    """Keep a top-left-origin rect fully within the visible frame of the
    screen under the release point, so a drop near an edge (the menu bar, a
    corner) never draws the dot/card off-screen where the user can't see or
    grab it."""
    vx, vtop, vw, vh = _visible_frame_topleft()
    x = max(vx, min(x, vx + vw - w))
    top = max(vtop, min(top, vtop + vh - h))
    return x, top


def _display_bounds():
    """Top-left-origin (x, y, w, h) of every attached display."""
    try:
        err, ids, cnt = Quartz.CGGetActiveDisplayList(16, None, None)
        if err:
            return []
        bounds = []
        for did in list(ids)[:cnt]:
            r = Quartz.CGDisplayBounds(did)
            bounds.append((r.origin.x, r.origin.y, r.size.width, r.size.height))
        return bounds
    except Exception:  # noqa: BLE001
        return []


def _covers_whole_display(b: dict) -> bool:
    """True when a window's bounds exactly fill one display, the signature
    of a full-screen Space. A merely maximized window sits BELOW the menu
    bar, so it never matches. This matters because synthetic mouse events in
    a full-screen Space are routed to the Space's owning app, never to our
    overlay dot; the robot's press can't grab the dot there, so auto mode
    is doomed and must not be attempted (it would cost the user a confusing
    ~2s pause before the card appears anyway).

    Deliberately under-detects two cases rather than risk flagging a
    maximized window (where the robot works): full-screen on a notched
    built-in display (the window sits below the safe-area strip, which is
    geometrically identical to maximized-below-the-menu-bar) and Split View
    (each window is half the display). Both degrade safely: the robot tries,
    gets no session, releases the button, and the card appears ~2s later."""
    return any(
        abs(b.get("X", 1e9) - dx) <= 1
        and abs(b.get("Y", 1e9) - dy) <= 1
        and abs(b.get("Width", 0) - dw) <= 1
        and abs(b.get("Height", 0) - dh) <= 1
        for (dx, dy, dw, dh) in _display_bounds()
    )


def _owner_under_release_point():
    """Activate and name the app whose frontmost normal window sits under the
    release point; return (owner_name, is_fullscreen), both falsy if there is
    no normal window under the point.

    Two facts drive this (both verified against CapCut):

    * A drop is refused unless the receiving app is active, the identical
      drop at the identical point succeeds frontmost and fails background.
      The user's gesture named their target, so activate it. That also
      leaves the editor focused after the clip lands, where the user is
      headed anyway.
    * When the user releases over empty desktop, or over an app living in
      another macOS Space, like a full-screen CapCut, there is NO normal
      window under the point in the current Space (None), so the caller
      falls back to the card (which joins all Spaces and can follow the user
      to the full-screen app).

    Window owner pid/name/bounds/layer need no extra permission (only window
    *titles* are gated behind screen recording). The list is front-to-back;
    layer 0 keeps it to normal windows, our own dot/card and things like the
    Dock or a Picture-in-Picture overlay live on higher layers and are
    skipped, so we report the real app beneath them."""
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
        name = w.get("kCGWindowOwnerName")
        if pid and pid != os.getpid():
            from AppKit import NSRunningApplication

            target = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            if target is not None and not target.isActive():
                target.activateWithOptions_(0)
                log(event="activated-target", pid=pid, name=name)
        return name, _covers_whole_display(b)
    return None, False


def _is_editor(owner: str | None) -> bool:
    return owner is not None and any(k in owner for k in EDITOR_ALLOWLIST)


def _stack_offset(index: int) -> tuple[float, float]:
    """(dx, dy) shift for the drag image of the index-th clip in a multi-clip
    hand-off. Each icon sits STACK_OFFSET points right and down from the one
    before it; HandoffView is unflipped (bottom-left origin) so "down" is a
    negative y. Index 0, and so any single-clip drag, sits right on the cursor,
    which keeps the common one-file path looking exactly as it did before."""
    return (index * STACK_OFFSET, -index * STACK_OFFSET)


class HandoffView(NSView):
    """The drag surface. A mouse press-and-move on it begins a native drag
    session carrying one or more real file URLs. Shared by both the auto-mode
    dot and the visible card."""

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
        # The footage lives on an external drive that can unmount between the
        # POST and this drag (a 5-minute card window is plenty of time). Never
        # drag a dead file:// URL; an editor would import a broken reference.
        # With a set, drop the clips that vanished and hand off whatever still
        # exists; only abort when the whole set is gone.
        live = [f for f in FILES if os.path.exists(f)]
        if not live:
            log(event="drag-abort-file-missing", count=len(FILES))
            return
        from AppKit import NSDraggingItem

        pt = self.convertPoint_fromView_(event.locationInWindow(), None)
        items = []
        for i, path in enumerate(live):
            # One NSDraggingItem per file, each with its own NSURL pasteboard
            # writer, cascaded by a small per-item offset so the session's drag
            # image reads as a stack of cards rather than a single icon.
            url = NSURL.fileURLWithPath_(path)
            item = NSDraggingItem.alloc().initWithPasteboardWriter_(url)
            icon = NSWorkspace.sharedWorkspace().iconForFile_(path)
            dx, dy = _stack_offset(i)
            item.setDraggingFrame_contents_(
                NSMakeRect(pt.x - 24 + dx, pt.y - 24 + dy, 48, 48), icon
            )
            items.append(item)
        self.beginDraggingSessionWithItems_event_source_(items, event, self)
        log(event="session-began", count=len(items))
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
        NSColor.colorWithCalibratedRed_green_blue_alpha_(
            ACCENT[0], ACCENT[1], ACCENT[2], 0.95
        ).set()
        NSBezierPath.bezierPathWithOvalInRect_(
            NSMakeRect(4, 4, DOT_R * 2 - 8, DOT_R * 2 - 8)
        ).fill()


class ChipView(HandoffView):
    """Card mode: a labeled pill the user drags into the target app."""

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(self.bounds())
        NSColor.colorWithCalibratedRed_green_blue_alpha_(
            CARD_BG[0], CARD_BG[1], CARD_BG[2], 0.98
        ).set()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(0, 0, CHIP_W, CHIP_H), 14, 14
        ).fill()
        NSColor.colorWithCalibratedRed_green_blue_alpha_(
            ACCENT[0], ACCENT[1], ACCENT[2], 1.0
        ).set()
        p = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(0.5, 0.5, CHIP_W - 1, CHIP_H - 1), 14, 14
        )
        p.setLineWidth_(1)
        p.stroke()


class Controller(NSObject):
    """Owns the windows and the mode flow: try auto, fall back to card."""

    def init(self):
        self = objc.super(Controller, self).init()
        if self is None:
            return None
        self.window = None
        self.auto_tried = False
        self.session_began = threading.Event()
        self.expire_timer = None
        return self

    # ---- windows ----

    @objc.python_method
    def _panel(self, frame_topleft, view):
        x, top, w, h = frame_topleft
        x, top = _clamp_topleft(x, top, w, h)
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
        # Space, the card must still be there after they swipe over to it.
        # 1 << 0 CanJoinAllSpaces, 1 << 8 FullScreenAuxiliary.
        panel.setCollectionBehavior_((1 << 0) | (1 << 8))
        view.setFrame_(NSMakeRect(0, 0, w, h))
        panel.setContentView_(view)
        view.on_session_began = self._sessionBegan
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

        hint = NSTextField.labelWithString_("drag me the last inch")
        hint.setFont_(NSFont.systemFontOfSize_(11))
        hint.setTextColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.55))
        hint.setFrame_(NSMakeRect(14, 8, CHIP_W - 44, 16))
        view.addSubview_(hint)

        # Explicit colour: without it the ✕ title takes the *system* control
        # colour, which is near-black, invisible on this dark card in Light
        # Mode. 22px keeps the only manual dismissal comfortably clickable.
        close = NSButton.alloc().initWithFrame_(
            NSMakeRect(CHIP_W - 28, CHIP_H - 28, 22, 22)
        )
        close.setAttributedTitle_(
            NSAttributedString.alloc().initWithString_attributes_(
                "✕",
                {
                    NSForegroundColorAttributeName: NSColor.colorWithCalibratedWhite_alpha_(
                        1.0, 0.6
                    )
                },
            )
        )
        close.setBordered_(False)
        close.setTarget_(self)
        close.setAction_("quit:")
        view.addSubview_(close)

        # Sit the card just above the release point so the cursor (still at
        # the release point) is not covering it; _clamp_topleft then keeps it
        # on-screen if the drop was near the top edge.
        self.window = self._panel(
            (DROP_X - CHIP_W / 2, DROP_Y - CHIP_H - 14, CHIP_W, CHIP_H), view
        )
        self.window.orderFrontRegardless()
        log(event="chip-shown", x=DROP_X, y=DROP_Y)

    # ---- flow ----

    def start(self):
        trusted = bool(Quartz.CGPreflightPostEventAccess())
        owner, fullscreen = _owner_under_release_point()
        editor = _is_editor(owner)
        log(
            event="start",
            count=len(FILES),
            auto_env=AUTO_OK,
            trusted=trusted,
            target=owner,
            editor=editor,
            fullscreen=fullscreen,
        )
        if AUTO_OK and trusted and editor and not fullscreen:
            self.auto_tried = True
            self.showDot()
            threading.Thread(target=self._robotFinish, daemon=True).start()
        else:
            if AUTO_OK and not trusted:
                self._maybePromptForEventAccess()
            self.showChip()
        self.expire_timer = (
            NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                EXPIRE_SECONDS, self, "expire:", None, False
            )
        )

    @objc.python_method
    def _sessionBegan(self):
        """Runs on the main thread (AppKit delivers mouseDragged there, even
        for a synthetic event). Unblocks the robot's wait AND cancels the
        expiry so a card the user grabs at the last second can't evaporate
        mid-drag."""
        self.session_began.set()
        if self.expire_timer is not None:
            self.expire_timer.invalidate()
            self.expire_timer = None

    def _maybePromptForEventAccess(self):
        """Ask macOS (once ever) to list Brolly under Privacy & Security ->
        Accessibility, so the user can flip the switch that unlocks the
        automatic finish. The marker file keeps this to a single prompt, and
        co-locates with the sidecar data dir so it's cleared with it."""
        marker = os.path.join(
            os.path.expanduser(
                os.environ.get("BROLL_DATA", "~/.sentrysearch/broll_data")
            ),
            "shelf_ax_prompted",
        )
        try:
            if os.path.exists(marker):
                return
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            Quartz.CGRequestPostEventAccess()
            with open(marker, "w") as f:
                f.write("prompted\n")
            log(event="ax-prompted")
        except OSError:
            pass

    def _robotFinish(self):
        """Synthetic-mouse completion of the user's gesture: press on the dot
        at the release point, pull out, come back, and drop. Runs on a worker
        thread; only posts CGEvents (thread-safe) and defers UI to the main
        thread. The out-and-back with a settle-wiggle is deliberate, CapCut's
        media grid wants a real dragging cadence before it accepts (verified:
        a straight fast in-drop is refused, this path is accepted)."""
        time.sleep(0.35)  # let the dot land and the target app finish activating
        x, y = DROP_X, DROP_Y
        # If the user is still physically holding the button (a very fast
        # release-then-POST), don't stack a synthetic press on top; bail to
        # the card so we never leave the button in a confused state.
        if Quartz.CGEventSourceButtonState(
            Quartz.kCGEventSourceStateHIDSystemState, Quartz.kCGMouseButtonLeft
        ):
            log(event="auto-abort-button-held")
            AppHelper.callAfter(self.showChip)
            return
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
            # The app under the release point refused the synthetic drop;
            # give the user the manual card instead of losing the gesture.
            self.auto_tried = False
            AppHelper.callAfter(self.showChip)
        # card-mode refusal: keep the card so the user can try again.

    def _quit(self):
        NSApplication.sharedApplication().terminate_(None)

    def quit_(self, sender):
        self._quit()

    def expire_(self, timer):
        log(event="expired")
        self._quit()

    def startTimer_(self, timer):
        self.start()


def _release_button_and_exit(signum, frame):
    """SIGTERM (a newer drag replaced us, or the server is shutting down) can
    arrive mid-robot, between the synthetic mouse-down and mouse-up. Post a
    compensating mouse-up at the current point so we never wedge the user's
    physical mouse in a held state, then exit. Harmless if no button was
    held. Belt to the server-side reap's braces."""
    try:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        _post_mouse(Quartz.kCGEventLeftMouseUp, loc.x, loc.y, click_state=1)
    except Exception:  # noqa: BLE001
        pass
    os._exit(0)


def main():
    if not (math.isfinite(DROP_X) and math.isfinite(DROP_Y)):
        log(event="error", error="non-finite drop point", x=DROP_X, y=DROP_Y)
        sys.exit(1)
    if not FILES:
        log(event="error", error="no file to hand off", count=0)
        sys.exit(1)
    if not any(os.path.exists(f) for f in FILES):
        log(event="error", error="no file exists", count=len(FILES))
        sys.exit(1)
    signal.signal(signal.SIGTERM, _release_button_and_exit)
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    controller = Controller.alloc().init()
    controller.retain()  # keep alive for the app's lifetime
    # Defer to the runloop so windows/timers attach to a running app.
    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        0.0, controller, "startTimer:", None, False
    )
    # NSApp run() (the proven path). The SIGTERM handler is best-effort: even
    # if it runs late under the runloop, the process doesn't die instantly
    # (we override the default), so _robotFinish reaches its own mouse-up
    # within the server's 2s terminate-then-reap window; the button is never
    # left held.
    app.run()


if __name__ == "__main__":
    main()
