//! What the window manager asks its X server, asked off the compositor's
//! thread.
//!
//! The window manager used to ask on the compositor's thread and wait for
//! the answers there: the attributes, geometry and properties of every new
//! window, every changed property, the selection's data, atom names. An X
//! server that answered slowly (a game holding its GPU, a client flooding
//! it, a server grab) or not at all (stopped, hung) stopped the compositor
//! with it: no input, no frames.
//!
//! Now the window manager's event thread asks. It reads an event, sends
//! the requests that event's handling needs, waits for the answers on its
//! own thread and only then hands the event and the answers
//! ([`Prefetched`]) to the compositor's thread, in the order the events
//! came. The handling there reads the answers and never waits. A server
//! that does not answer holds the event thread (and the events after it),
//! never the compositor; it is never cut off for it (a window manager
//! with a round-trip limit still is: the limit times the waits on any
//! thread), and [`XwmConnection::unanswered_since`] says how long it has
//! kept the event thread waiting.
//!
//! What the compositor's thread looks up later lives on the connection:
//! atom names (learnt here, or interned here when the compositor's thread
//! asks for them with [`XwmConnection::intern_later`]) and the server's
//! clock (measured once, at the start).

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

use calloop::channel::Sender;
use tracing::{debug, warn};
use x11rb::{
    connection::Connection,
    cookie::Cookie,
    errors::{ConnectionError, ReplyError},
    properties::{WmClass, WmHints, WmSizeHints},
    protocol::{
        Event,
        randr::{ConnectionExt as _, Notify},
        sync::{ConnectionExt as _, QueryCounterReply},
        xproto::{
            Atom, AtomEnum, ChangeWindowAttributesAux, ClientMessageEvent, ConnectionExt as _, EventMask,
            GetGeometryReply, GetPropertyReply, GetWindowAttributesReply, Property, Window, WindowClass,
        },
    },
    x11_utils::TryParse,
};

use super::{Atoms, XwmConnection};

/// A property read: `None` when the server sent no reply (an X error, sent
/// as an event instead).
pub(super) type PropResult = Result<Option<GetPropertyReply>, ConnectionError>;

/// The atoms a window's property cache follows (and that are read for a
/// window on its `PropertyNotify`).
pub(super) fn is_window_property(atoms: &Atoms, atom: Atom) -> bool {
    [
        atoms._NET_WM_NAME,
        AtomEnum::WM_NAME.into(),
        AtomEnum::WM_CLASS.into(),
        atoms.WM_PROTOCOLS,
        atoms.WM_HINTS,
        AtomEnum::WM_NORMAL_HINTS.into(),
        AtomEnum::WM_TRANSIENT_FOR.into(),
        atoms._NET_WM_WINDOW_TYPE,
        atoms._MOTIF_WM_HINTS,
        atoms._NET_STARTUP_ID,
        atoms._NET_WM_PID,
        atoms._NET_WM_WINDOW_OPACITY,
        atoms._NET_WM_OPAQUE_REGION,
        atoms._GTK_FRAME_EXTENTS,
        atoms._NET_WM_SYNC_REQUEST_COUNTER,
        atoms.XdndAware,
        atoms.XdndProxy,
    ]
    .contains(&atom)
}

/// A window's properties as read for the window manager: each field is
/// `None` when it was not asked this time.
#[derive(Debug, Default)]
pub(super) struct WindowProps {
    /// `_NET_WM_NAME`, then `WM_NAME`.
    pub(super) title: Option<(PropResult, PropResult)>,
    pub(super) class: Option<Result<Option<WmClass>, ConnectionError>>,
    pub(super) protocols: Option<PropResult>,
    pub(super) sync_counter: Option<SyncCounterRead>,
    pub(super) hints: Option<Result<Option<WmHints>, ConnectionError>>,
    pub(super) normal_hints: Option<Result<Option<WmSizeHints>, ConnectionError>>,
    pub(super) transient_for: Option<PropResult>,
    pub(super) window_type: Option<PropResult>,
    pub(super) motif_hints: Option<PropResult>,
    pub(super) startup_id: Option<PropResult>,
    pub(super) pid: Option<PropResult>,
    pub(super) opacity: Option<PropResult>,
    pub(super) opaque_region: Option<PropResult>,
    pub(super) frame_extents: Option<PropResult>,
    /// Where an XDND drag over the window is announced and the XDND
    /// version the window speaks there: `None` when it takes no drops.
    pub(super) xdnd: Option<Option<(Window, u32)>>,
}

/// `_NET_WM_SYNC_REQUEST_COUNTER`, and an extended counter's value.
#[derive(Debug)]
pub(super) struct SyncCounterRead {
    pub(super) property: PropResult,
    pub(super) extended_value: Option<Result<Option<QueryCounterReply>, ConnectionError>>,
}

fn got<R: TryParse>(sent: Result<Cookie<'_, XwmConnection, R>, ConnectionError>) -> Result<Option<R>, ConnectionError> {
    sent.and_then(|cookie| cookie.reply_unchecked())
}

impl WindowProps {
    /// Reads `window`'s properties: all of them, or those `atom` is part
    /// of. Every request goes out before the first answer is waited for.
    pub(super) fn read(conn: &XwmConnection, atoms: &Atoms, window: Window, atom: Option<Atom>) -> Self {
        let want = |of: Atom| atom.is_none_or(|atom| atom == of);
        let prop = |name: Atom, type_: Atom, len: u32| {
            conn.get_property(false, window, name, type_, 0, len)
        };
        let any: Atom = AtomEnum::ANY.into();
        let cardinal: Atom = AtomEnum::CARDINAL.into();

        let title = (want(atoms._NET_WM_NAME) || want(AtomEnum::WM_NAME.into()))
            .then(|| (prop(atoms._NET_WM_NAME, any, 2048), prop(AtomEnum::WM_NAME.into(), any, 2048)));
        let class = want(AtomEnum::WM_CLASS.into()).then(|| WmClass::get(conn, window));
        let protocols = want(atoms.WM_PROTOCOLS).then(|| prop(atoms.WM_PROTOCOLS, AtomEnum::ATOM.into(), 2048));
        let sync_counter = (want(atoms.WM_PROTOCOLS) || want(atoms._NET_WM_SYNC_REQUEST_COUNTER))
            .then(|| prop(atoms._NET_WM_SYNC_REQUEST_COUNTER, cardinal, 2));
        let hints = want(atoms.WM_HINTS).then(|| WmHints::get(conn, window));
        let normal_hints =
            want(AtomEnum::WM_NORMAL_HINTS.into()).then(|| WmSizeHints::get_normal_hints(conn, window));
        let transient_for = want(AtomEnum::WM_TRANSIENT_FOR.into())
            .then(|| prop(AtomEnum::WM_TRANSIENT_FOR.into(), AtomEnum::WINDOW.into(), 2048));
        let window_type = want(atoms._NET_WM_WINDOW_TYPE)
            .then(|| prop(atoms._NET_WM_WINDOW_TYPE, AtomEnum::ATOM.into(), 1024));
        let motif_hints = want(atoms._MOTIF_WM_HINTS).then(|| prop(atoms._MOTIF_WM_HINTS, any, 2048));
        let startup_id = want(atoms._NET_STARTUP_ID).then(|| prop(atoms._NET_STARTUP_ID, any, 2048));
        let pid = want(atoms._NET_WM_PID).then(|| prop(atoms._NET_WM_PID, cardinal, 1));
        let opacity = want(atoms._NET_WM_WINDOW_OPACITY).then(|| prop(atoms._NET_WM_WINDOW_OPACITY, cardinal, 1));
        let opaque_region =
            want(atoms._NET_WM_OPAQUE_REGION).then(|| prop(atoms._NET_WM_OPAQUE_REGION, cardinal, u32::MAX));
        let frame_extents = want(atoms._GTK_FRAME_EXTENTS).then(|| prop(atoms._GTK_FRAME_EXTENTS, cardinal, 4));
        let xdnd = (want(atoms.XdndAware) || want(atoms.XdndProxy)).then(|| {
            (
                prop(atoms.XdndProxy, AtomEnum::WINDOW.into(), 1),
                prop(atoms.XdndAware, any, 1),
            )
        });

        let sync_counter = sync_counter.map(|sent| {
            let property = got(sent);
            let extended = property
                .as_ref()
                .ok()
                .and_then(|reply| reply.as_ref()?.value32()?.nth(1));
            let extended_value = extended.map(|counter| got(conn.sync_query_counter(counter)));
            SyncCounterRead {
                property,
                extended_value,
            }
        });

        WindowProps {
            title: title.map(|(net, wm)| (got(net), got(wm))),
            class: class.map(|sent| sent.and_then(|cookie| cookie.reply_unchecked())),
            protocols: protocols.map(got),
            sync_counter,
            hints: hints.map(|sent| sent.and_then(|cookie| cookie.reply_unchecked())),
            normal_hints: normal_hints.map(|sent| sent.and_then(|cookie| cookie.reply_unchecked())),
            transient_for: transient_for.map(got),
            window_type: window_type.map(got),
            motif_hints: motif_hints.map(got),
            startup_id: startup_id.map(got),
            pid: pid.map(got),
            opacity: opacity.map(got),
            opaque_region: opaque_region.map(got),
            frame_extents: frame_extents.map(got),
            xdnd: xdnd.map(|(proxy, aware)| xdnd_target(conn, atoms, window, got(proxy), aware)),
        }
    }
}

/// Where a drag over `window` is announced (its verified `XdndProxy`, or
/// itself) and the version it speaks there (`XdndAware`), as the XDND
/// specification has it.
fn xdnd_target(
    conn: &XwmConnection,
    atoms: &Atoms,
    window: Window,
    proxy: PropResult,
    aware: Result<Cookie<'_, XwmConnection, GetPropertyReply>, ConnectionError>,
) -> Option<(Window, u32)> {
    let proxy = proxy.ok()?.and_then(|prop| prop.value32()?.next());
    let (target, aware) = match proxy {
        Some(proxy) => {
            drop(aware);
            let verify = conn.get_property(false, proxy, atoms.XdndProxy, AtomEnum::WINDOW, 0, 1);
            let aware = conn.get_property(false, proxy, atoms.XdndAware, AtomEnum::ANY, 0, 1);
            let verify = got(verify).ok()?.and_then(|prop| prop.value32()?.next());
            if verify == Some(proxy) {
                (proxy, aware)
            } else {
                drop(aware);
                // Not a proxy that names itself: none, the window is asked.
                (window, conn.get_property(false, window, atoms.XdndAware, AtomEnum::ANY, 0, 1))
            }
        }
        None => (window, aware),
    };
    let prop = aware.ok()?.reply().ok()?;
    if prop.type_ != u32::from(AtomEnum::ATOM) {
        return None;
    }
    Some((target, prop.value32()?.next()?))
}

/// A `MapRequest`'s answers.
#[derive(Debug)]
pub(super) struct MapRead {
    pub(super) geometry: Result<GetGeometryReply, ReplyError>,
    pub(super) attributes: Result<GetWindowAttributesReply, ReplyError>,
    pub(super) net_state: Result<GetPropertyReply, ReplyError>,
    pub(super) hints: Result<Option<WmHints>, ConnectionError>,
}

/// A `CreateNotify`'s answers: `geometry` and `props` only for an
/// input-output window (which the event thread selected property and
/// focus changes on before reading).
#[derive(Debug)]
pub(super) struct CreateRead {
    pub(super) attributes: Result<GetWindowAttributesReply, ReplyError>,
    pub(super) geometry: Option<Result<GetGeometryReply, ReplyError>>,
    pub(super) props: Option<WindowProps>,
}

/// What an event's handling needs of the server, read by the event thread.
#[derive(Debug, Default)]
pub(super) enum Prefetched {
    /// Nothing to read.
    #[default]
    Nothing,
    Create(CreateRead),
    Map(MapRead),
    /// A `PropertyNotify`'s new value of a window's property.
    Property(WindowProps),
    /// `_WL_SELECTION` of a `SelectionNotify`'s requestor (read and
    /// deleted), or an incremental transfer's next chunk.
    Selection(PropResult),
    /// The primary output after a RandR output change: its id, its name.
    Randr(Result<(u32, Option<String>), ReplyError>),
    /// An `XdndEnter`'s source's `XdndTypeList`, when it has more types
    /// than the message holds.
    DndTypes(Result<GetPropertyReply, ReplyError>),
}

/// The names the compositor's thread looks up, both ways.
#[derive(Debug, Default)]
struct AtomNames {
    by_atom: HashMap<Atom, String>,
    by_name: HashMap<String, Atom>,
}

/// The connection's part of the off-loop asking.
#[derive(Debug, Default)]
pub(crate) struct OffLoopState {
    names: Mutex<AtomNames>,
    to_intern: Mutex<VecDeque<Vec<String>>>,
    /// Our window and the message type that wake the event thread for a
    /// batch of names to intern.
    wake: OnceLock<(Window, Atom)>,
    /// Since when the event thread waits for the server's answers.
    unanswered: Mutex<Option<Instant>>,
    /// The server's time (`SERVERTIME`, ms) at an instant of ours.
    server_clock: OnceLock<(Instant, u64)>,
}

/// How long an answer may take before it is logged.
const SLOW: Duration = Duration::from_secs(1);

impl XwmConnection {
    /// Since when the server keeps the window manager's event thread
    /// waiting for an answer (`None`: it waits for nothing now). The
    /// compositor never waits for it; its X11 windows do.
    pub fn unanswered_since(&self) -> Option<Instant> {
        *self.off_loop.unanswered.lock().unwrap()
    }

    /// A name learnt for `atom`, if any.
    pub(super) fn cached_atom_name(&self, atom: Atom) -> Option<String> {
        self.off_loop.names.lock().unwrap().by_atom.get(&atom).cloned()
    }

    /// The atom of `name`, if it was interned or named here.
    pub(super) fn cached_atom(&self, name: &str) -> Option<Atom> {
        self.off_loop.names.lock().unwrap().by_name.get(name).copied()
    }

    /// For log lines: an atom's name when known, else its number.
    pub(super) fn atom_label(&self, atom: Atom) -> String {
        self.cached_atom_name(atom).unwrap_or_else(|| format!("atom {atom}"))
    }

    fn remember(&self, atom: Atom, name: String) {
        let mut names = self.off_loop.names.lock().unwrap();
        names.by_name.insert(name.clone(), atom);
        names.by_atom.insert(atom, name);
    }

    /// Interns `names` on the event thread, in order with the events: an
    /// X client's request that follows what the compositor sends after
    /// this call finds them interned.
    pub(super) fn intern_later(&self, names: impl IntoIterator<Item = String>) {
        let names: Vec<String> = names.into_iter().filter(|name| self.cached_atom(name).is_none()).collect();
        if names.is_empty() {
            return;
        }
        let Some(&(window, type_)) = self.off_loop.wake.get() else {
            return;
        };
        self.off_loop.to_intern.lock().unwrap().push_back(names);
        let event = ClientMessageEvent::new(32, window, type_, [0u32; 5]);
        if let Err(err) = self
            .send_event(false, window, EventMask::NO_EVENT, event)
            .and_then(|_| self.flush())
        {
            warn!(?err, "Unable to ask the window manager's event thread to intern atoms");
        }
    }

    /// Interns `names` here and waits for the answers: the start's and the
    /// event thread's.
    pub(super) fn intern_now<'a>(&self, names: impl IntoIterator<Item = &'a str>) {
        let sent: Vec<_> = names
            .into_iter()
            .filter(|name| self.cached_atom(name).is_none())
            .map(|name| (name, self.intern_atom(false, name.as_bytes())))
            .collect();
        for (name, cookie) in sent {
            if let Ok(Some(reply)) = got(cookie) {
                self.remember(reply.atom, name.to_owned());
            }
        }
    }

    /// Names the `atoms` not named yet, and waits for the answers.
    pub(super) fn name_now(&self, atoms: impl IntoIterator<Item = Atom>) {
        let sent: Vec<_> = atoms
            .into_iter()
            .filter(|atom| *atom != x11rb::NONE)
            .collect::<HashSet<_>>()
            .into_iter()
            .filter(|atom| self.cached_atom_name(*atom).is_none())
            .map(|atom| (atom, self.get_atom_name(atom)))
            .collect();
        for (atom, cookie) in sent {
            if let Ok(Some(reply)) = got(cookie) {
                if let Ok(name) = String::from_utf8(reply.name) {
                    self.remember(atom, name);
                }
            }
        }
    }

    /// Where [`intern_later`](Self::intern_later) wakes the event thread.
    pub(super) fn set_wake(&self, window: Window, type_: Atom) {
        let _ = self.off_loop.wake.set((window, type_));
    }

    /// Notes the server's time now (asked by the start).
    pub(super) fn set_server_clock(&self, at: Instant, server_ms: u64) {
        let _ = self.off_loop.server_clock.set((at, server_ms));
    }

    /// The server's time now, in ms of its `SERVERTIME` counter, without
    /// asking it: its counter and our clock are both monotonic, so it is
    /// what it was at the start plus what passed since.
    pub(super) fn server_time_now(&self) -> Option<u64> {
        let (at, server_ms) = *self.off_loop.server_clock.get()?;
        Some(server_ms.wrapping_add(at.elapsed().as_millis() as u64))
    }

    /// Runs `ask` (which waits for the server) as the event thread's wait.
    fn waiting<T>(&self, ask: impl FnOnce() -> T) -> T {
        let began = Instant::now();
        *self.off_loop.unanswered.lock().unwrap() = Some(began);
        let result = ask();
        *self.off_loop.unanswered.lock().unwrap() = None;
        let took = began.elapsed();
        if took >= SLOW {
            warn!(?took, "X server answered its window manager late (the compositor did not wait for it)");
        }
        result
    }

    /// The window was made by this connection (the window manager's own:
    /// its frames, selection and transfer windows).
    pub(super) fn is_ours(&self, window: Window) -> bool {
        let setup = self.setup();
        window & !setup.resource_id_mask == setup.resource_id_base
    }
}

/// The event thread: reads an event, reads what its handling needs, hands
/// both on. Ends when the connection fails or the receiver is gone.
pub(super) fn run_event_thread(conn: std::sync::Arc<XwmConnection>, atoms: Atoms, sender: Sender<(Event, Prefetched)>) {
    let mut incr = HashSet::new();
    loop {
        let event = match conn.wait_for_event() {
            Ok(event) => event,
            Err(err) => {
                debug!("X11 window manager's event thread exits: {}", err);
                break;
            }
        };
        if let Event::ClientMessage(msg) = &event {
            if msg.type_ == atoms._SMITHAY_XWM_INTERN {
                let names = conn.off_loop.to_intern.lock().unwrap().pop_front();
                if let Some(names) = names {
                    conn.waiting(|| conn.intern_now(names.iter().map(String::as_str)));
                }
                continue;
            }
        }
        let prefetched = conn.waiting(|| prefetch(&conn, &atoms, &mut incr, &event));
        if sender.send((event, prefetched)).is_err() {
            break;
        }
    }
}

fn prefetch(conn: &XwmConnection, atoms: &Atoms, incr: &mut HashSet<Window>, event: &Event) -> Prefetched {
    match event {
        Event::CreateNotify(n) if !conn.is_ours(n.window) => {
            let attributes = conn.get_window_attributes(n.window).map_err(ReplyError::from).and_then(|c| c.reply());
            let input_output = attributes.as_ref().is_ok_and(|attrs| attrs.class == WindowClass::INPUT_OUTPUT);
            let (geometry, props) = if input_output {
                // Before the properties are read: a property the client
                // sets later is heard of.
                let selected = conn.change_window_attributes(
                    n.window,
                    &ChangeWindowAttributesAux::new().event_mask(EventMask::PROPERTY_CHANGE | EventMask::FOCUS_CHANGE),
                );
                if let Err(err) = selected.and_then(|_| conn.flush()) {
                    warn!(window = n.window, ?err, "Unable to select a new X11 window's events");
                }
                let geometry = conn.get_geometry(n.window).map_err(ReplyError::from).and_then(|c| c.reply());
                (Some(geometry), Some(WindowProps::read(conn, atoms, n.window, None)))
            } else {
                (None, None)
            };
            Prefetched::Create(CreateRead {
                attributes,
                geometry,
                props,
            })
        }
        Event::MapRequest(r) => {
            let geometry = conn.get_geometry(r.window);
            let attributes = conn.get_window_attributes(r.window);
            let net_state = conn.get_property(false, r.window, atoms._NET_WM_STATE, AtomEnum::ATOM, 0, 1024);
            let hints = WmHints::get(conn, r.window);
            Prefetched::Map(MapRead {
                geometry: geometry.map_err(ReplyError::from).and_then(|c| c.reply()),
                attributes: attributes.map_err(ReplyError::from).and_then(|c| c.reply()),
                net_state: net_state.map_err(ReplyError::from).and_then(|c| c.reply()),
                hints: hints.and_then(|c| c.reply_unchecked()),
            })
        }
        Event::PropertyNotify(n) if n.atom == atoms._WL_SELECTION => {
            if n.state == Property::NEW_VALUE && incr.contains(&n.window) {
                let chunk = got(conn.get_property(true, n.window, atoms._WL_SELECTION, AtomEnum::ANY, 0, 0x1fffffff));
                if chunk.as_ref().is_ok_and(|chunk| chunk.as_ref().is_some_and(|chunk| chunk.value_len == 0)) {
                    incr.remove(&n.window);
                }
                Prefetched::Selection(chunk)
            } else {
                Prefetched::Nothing
            }
        }
        Event::PropertyNotify(n) if !conn.is_ours(n.window) && is_window_property(atoms, n.atom) => {
            Prefetched::Property(WindowProps::read(conn, atoms, n.window, Some(n.atom)))
        }
        Event::DestroyNotify(n) => {
            incr.remove(&n.window);
            Prefetched::Nothing
        }
        Event::SelectionNotify(n)
            if [atoms.CLIPBOARD, atoms.PRIMARY, atoms.XdndSelection].contains(&n.selection)
                && n.target != u32::from(AtomEnum::NONE) =>
        {
            let targets = n.target == atoms.TARGETS;
            let len = if targets { 4096 } else { 0x1fffffff };
            let prop = got(conn.get_property(true, n.requestor, atoms._WL_SELECTION, AtomEnum::ANY, 0, len));
            if let Ok(Some(prop)) = &prop {
                if targets && prop.type_ == u32::from(AtomEnum::ATOM) {
                    // What the handling turns into mime types.
                    if let Some(values) = prop.value32() {
                        conn.name_now(values);
                    }
                } else if !targets && prop.type_ == atoms.INCR {
                    incr.insert(n.requestor);
                }
            }
            Prefetched::Selection(prop)
        }
        Event::SelectionNotify(n) => {
            incr.remove(&n.requestor);
            Prefetched::Nothing
        }
        Event::SelectionRequest(n) => {
            // The mime type an X client asks for, by its atom's name.
            conn.name_now([n.target]);
            Prefetched::Nothing
        }
        Event::ClientMessage(msg) if msg.type_ == atoms.XdndEnter => {
            let data = msg.data.as_data32();
            if data[1] & 1 == 0 {
                conn.name_now(data[2..5].iter().copied());
                Prefetched::Nothing
            } else {
                let types = conn
                    .get_property(false, data[0], atoms.XdndTypeList, AtomEnum::ANY, 0, 0x1fffffff)
                    .map_err(ReplyError::from)
                    .and_then(|c| c.reply());
                if let Ok(types) = &types {
                    if let Some(values) = types.value32() {
                        conn.name_now(values);
                    }
                }
                Prefetched::DndTypes(types)
            }
        }
        Event::RandrNotify(n) if n.sub_code == Notify::OUTPUT_CHANGE => {
            Prefetched::Randr(primary_output(conn, conn.setup().roots[0].root))
        }
        _ => Prefetched::Nothing,
    }
}

/// The primary output's id and name (as RandR knows it).
pub(super) fn primary_output(conn: &XwmConnection, root: Window) -> Result<(u32, Option<String>), ReplyError> {
    let primary = conn.randr_get_output_primary(root)?.reply()?.output;
    if primary == x11rb::NONE {
        return Ok((primary, None));
    }
    let resources = conn.randr_get_screen_resources_current(root)?.reply()?;
    let info = conn.randr_get_output_info(primary, resources.config_timestamp)?.reply()?;
    Ok((primary, Some(String::from_utf8_lossy(&info.name).into_owned())))
}
