//! Interactive Unix-socket session server (`serve`) and client (`ask`) built on
//! `forge_lab::command::parse` and `forge_lab::route::Recorder`.

#[cfg(any(unix, test))]
use std::path::PathBuf;

#[cfg(any(unix, test))]
use forge_lab::command::{self, Command, LONGEST_MS};
#[cfg(any(unix, test))]
use forge_lab::picture::Screen;
#[cfg(any(unix, test))]
use forge_lab::route::Recorder;

#[cfg(any(unix, test))]
use crate::session::{JPEG_QUALITY, Ps2Session, ms_to_frames, pad_input_for_buttons};

/// Result of dispatching one parsed command line.
#[cfg(any(unix, test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DispatchOutcome {
    /// Session remains alive and waits for more commands.
    Continue(String),
    /// Session received `quit` and should shut down cleanly.
    Quit(String),
}

/// Belt-and-suspenders check ensuring state/screen names never escape the
/// session folder.
#[cfg(any(unix, test))]
fn is_safe_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 32 && name.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Interactive paused session driven by `forge_lab::command::Command`.
#[cfg(any(unix, test))]
pub(crate) struct InteractiveSession {
    session: Ps2Session,
    out: PathBuf,
    recorder: Recorder,
}

#[cfg(any(unix, test))]
impl InteractiveSession {
    /// Initializes the session output and `states/` folders, loading `memcard0.ps2`
    /// if present so memory card saves persist across sessions.
    pub(crate) fn new(mut session: Ps2Session, out: PathBuf) -> Result<Self, String> {
        std::fs::create_dir_all(out.join("states"))
            .map_err(|e| format!("{}: {e}", out.display()))?;
        let mc_path = out.join("memcard0.ps2");
        if let Ok(bytes) = std::fs::read(&mc_path) {
            session.load_memcard0(bytes);
        }
        Ok(Self { session, out, recorder: Recorder::default() })
    }

    /// Flushes port 0 memory card flash bytes to `out/memcard0.ps2`.
    fn flush_memcard0(&self) -> Result<(), String> {
        let bytes = self.session.memcard0_bytes();
        if !bytes.is_empty() {
            let path = self.out.join("memcard0.ps2");
            std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    }

    /// Writes the current frame as `screen.jpg` inside the session directory.
    fn write_screen(&mut self) -> Result<(), String> {
        let jpg = self.session.encode_jpeg(JPEG_QUALITY)?;
        let path = self.out.join("screen.jpg");
        std::fs::write(&path, jpg).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses `line` with `forge_lab::command::parse` and executes every
    /// command in order.
    pub(crate) fn execute_line(&mut self, line: &str) -> Result<DispatchOutcome, String> {
        let commands = command::parse(line)?;
        if commands.is_empty() {
            return Err("empty command".into());
        }
        let mut notes: Vec<String> = Vec::new();
        for cmd in commands {
            match cmd {
                Command::Press { buttons, hold_ms, run_ms } => {
                    // Validate button names before stepping any frame.
                    let _ = pad_input_for_buttons(&buttons)?;
                    let rate = self.session.rate();
                    let hold_frames = ms_to_frames(hold_ms, rate);
                    let run_frames = ms_to_frames(run_ms, rate);
                    if buttons.is_empty() {
                        self.session.clear_buttons();
                    } else {
                        self.session.set_buttons(&buttons)?;
                    }
                    for _ in 0..hold_frames {
                        self.session.step_frame();
                    }
                    self.session.clear_buttons();
                    for _ in 0..run_frames {
                        self.session.step_frame();
                    }
                    self.recorder.press(&buttons, hold_ms, run_ms);
                    self.write_screen()?;
                    notes.push(format!("press({})", buttons.join("+")));
                }
                Command::Wait(ms) => {
                    let frames = ms_to_frames(ms, self.session.rate());
                    self.session.clear_buttons();
                    for _ in 0..frames {
                        self.session.step_frame();
                    }
                    self.recorder.wait(ms);
                    self.write_screen()?;
                    notes.push(format!("wait({ms})"));
                }
                Command::Settle { max_ms, still_ms } => {
                    let rate = self.session.rate();
                    let max_frames = ms_to_frames(max_ms, rate).max(1);
                    let need_still = ms_to_frames(still_ms, rate);
                    let step_chunk = ms_to_frames(150, rate).max(1);
                    self.session.clear_buttons();

                    let mut prev = self.session.print();
                    let mut ran = 0u32;
                    let mut still = 0u32;
                    while ran < max_frames {
                        let chunk = step_chunk.min(max_frames - ran);
                        for _ in 0..chunk {
                            self.session.step_frame();
                        }
                        ran += chunk;
                        let cur = self.session.print();
                        let unchanged = match (&prev, &cur) {
                            (Some(a), Some(b)) => a.distance(b) <= 1.0,
                            _ => false,
                        };
                        if unchanged {
                            still += chunk;
                            if still >= need_still {
                                break;
                            }
                        } else {
                            still = 0;
                        }
                        prev = cur;
                    }
                    let elapsed_ms =
                        ((f64::from(ran) * 1000.0 / rate).round() as u64).min(LONGEST_MS);
                    self.recorder.wait(elapsed_ms);
                    self.write_screen()?;
                    notes.push(format!("settle({elapsed_ms}ms)"));
                }
                Command::Save(name) => {
                    if !is_safe_name(&name) {
                        return Err(format!("invalid savestate name '{name}'"));
                    }
                    let bytes = self.session.save_state();
                    let path = self.out.join("states").join(format!("{name}.state"));
                    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
                    self.flush_memcard0()?;
                    notes.push(format!("save({name})"));
                }
                Command::Load(name) => {
                    if !is_safe_name(&name) {
                        return Err(format!("invalid savestate name '{name}'"));
                    }
                    let path = self.out.join("states").join(format!("{name}.state"));
                    let bytes =
                        std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                    self.session.load_state(&bytes)?;
                    self.write_screen()?;
                    notes.push(format!("load({name})"));
                }
                Command::Mark(name) => {
                    if !is_safe_name(&name) {
                        return Err(format!("invalid mark name '{name}'"));
                    }
                    let rate = self.session.rate();
                    let gap = ms_to_frames(150, rate).max(1);
                    let mut samples = Vec::with_capacity(3);
                    for sample_idx in 0..3 {
                        if sample_idx > 0 {
                            for _ in 0..gap {
                                self.session.step_frame();
                            }
                        }
                        if let Some(print) = self.session.print() {
                            samples.push(print);
                        }
                    }
                    let screen = Screen::learn(&samples)?;
                    self.recorder.mark(&name, screen);
                    if let Some(route) = self
                        .recorder
                        .route(&self.session.identity.id, &self.session.identity.release)
                    {
                        let json =
                            serde_json::to_string_pretty(&route).map_err(|e| e.to_string())?;
                        let path = self.out.join("route.json");
                        std::fs::write(&path, json)
                            .map_err(|e| format!("{}: {e}", path.display()))?;
                    }
                    notes.push(format!("mark({name})"));
                }
                Command::Prove(ms) => match self.session.prove(ms)? {
                    Some(control) => notes.push(format!(
                        "prove(proven={},noise={:.2},lr={:.2},idle={:.2})",
                        control.proven(),
                        control.noise,
                        control.left_right,
                        control.idle_input
                    )),
                    None => notes.push("prove(no-measurement)".to_owned()),
                },
                Command::Quit => {
                    return Ok(DispatchOutcome::Quit(format!(
                        "ok quit frames={}",
                        self.session.frames()
                    )));
                }
            }
        }
        Ok(DispatchOutcome::Continue(format!(
            "ok frames={} {}",
            self.session.frames(),
            notes.join(" ")
        )))
    }
}

#[cfg(unix)]
mod unix_ipc {
    use std::io::{BufRead, BufReader, Write};
    use std::net::Shutdown;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};

    use super::{DispatchOutcome, InteractiveSession};
    use crate::identify;
    use crate::session::Ps2Session;
    use crate::sweep::{SYSTEM_ID, check_not_blocked};
    use forge_lab::command;

    /// Removes the Unix socket path when dropped.
    struct SocketGuard(PathBuf);

    impl Drop for SocketGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Drives accepted connections on `listener` until a `quit` command arrives.
    pub(crate) fn serve_listener(
        listener: &UnixListener,
        interactive: &mut InteractiveSession,
    ) -> Result<(), String> {
        for incoming in listener.incoming() {
            let mut stream = incoming.map_err(|e| format!("accept failed: {e}"))?;
            let mut line = String::new();
            {
                let mut reader = BufReader::new(&stream);
                reader.read_line(&mut line).map_err(|e| format!("read failed: {e}"))?;
            }
            let (reply, should_quit) = match interactive.execute_line(line.trim()) {
                Ok(DispatchOutcome::Continue(msg)) => (msg, false),
                Ok(DispatchOutcome::Quit(msg)) => (msg, true),
                Err(why) => (format!("err {why}"), false),
            };
            let _ = writeln!(stream, "{reply}");
            let _ = stream.flush();
            if should_quit {
                break;
            }
        }
        Ok(())
    }

    /// Opens `game` read-only and serves interactive commands over a Unix socket
    /// at `out/socket`.
    pub(crate) fn serve(game: &Path, out: &Path) -> Result<(), String> {
        let ident = identify::identify_path(game)?;
        check_not_blocked(SYSTEM_ID, &ident.id)?;
        let session = Ps2Session::open(game, ident)?;
        let mut interactive = InteractiveSession::new(session, out.to_path_buf())?;

        let socket_path = out.join("socket");
        if socket_path.exists() {
            std::fs::remove_file(&socket_path)
                .map_err(|e| format!("{}: {e}", socket_path.display()))?;
        }
        let listener = UnixListener::bind(&socket_path)
            .map_err(|e| format!("{}: {e}", socket_path.display()))?;
        let _guard = SocketGuard(socket_path.clone());

        println!("{}", socket_path.display());
        let _ = std::io::stdout().flush();
        serve_listener(&listener, &mut interactive)
    }

    /// Sends one semicolon-separated command line to a running `serve` socket.
    pub(crate) fn ask(socket: &Path, command_line: &str) -> Result<String, String> {
        let trimmed = command_line.trim();
        if trimmed.is_empty() {
            return Err("ask requires at least one command".into());
        }
        // Validate locally before connecting so syntax errors fail fast.
        let _ = command::parse(trimmed)?;

        let mut stream =
            UnixStream::connect(socket).map_err(|e| format!("{}: {e}", socket.display()))?;
        writeln!(stream, "{trimmed}").map_err(|e| format!("{}: {e}", socket.display()))?;
        stream.flush().map_err(|e| format!("{}: {e}", socket.display()))?;
        let _ = stream.shutdown(Shutdown::Write);

        let mut reply = String::new();
        let mut reader = BufReader::new(stream);
        reader.read_line(&mut reply).map_err(|e| format!("{}: {e}", socket.display()))?;
        let reply = reply.trim_end_matches(['\r', '\n']).to_owned();
        if let Some(err) = reply.strip_prefix("err ") {
            Err(err.to_owned())
        } else if reply.is_empty() {
            Err("empty reply from ps2emu-lab serve".into())
        } else {
            Ok(reply)
        }
    }
}

#[cfg(all(unix, test))]
pub(crate) use unix_ipc::serve_listener;
#[cfg(unix)]
pub(crate) use unix_ipc::{ask, serve};

#[cfg(not(unix))]
pub(crate) fn serve(_game: &std::path::Path, _out: &std::path::Path) -> Result<(), String> {
    Err("serve requires Unix domain sockets (unsupported on this platform)".into())
}

#[cfg(not(unix))]
pub(crate) fn ask(_socket: &std::path::Path, _command_line: &str) -> Result<String, String> {
    Err("ask requires Unix domain sockets (unsupported on this platform)".into())
}
