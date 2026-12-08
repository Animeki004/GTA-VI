//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads;
//! `-Qstrip_debug` defensively ensures no debug container section is emitted
//! (without `-Zi`/`-Zs`, current SDK 10.0.26100 emits none, keeping `.dxil`
//! outputs byte-for-byte identical).
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `LARP_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it in `main`.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    replacements();
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// Compile options extra to `-O3`: optional include directory and `-DLARP_NO_RT`.
struct CompileExtra<'a> {
    include_dir: Option<&'a Path>,
    no_rt: bool,
}

const NO_RT_SHIM: &str = r#"#ifndef LARP_NO_RT_SHIM
#define LARP_NO_RT_SHIM
struct LarpNoRtRayQuery {
    void TraceRayInline(uint accel, uint flags, uint mask, RayDesc ray) {}
    bool Proceed() { return false; }
    void Abort() {}
    void CommitNonOpaqueTriangleHit() {}
    uint CandidateType() { return 0u; }
    uint CommittedStatus() { return 0u; }
    float CandidateTriangleRayT() { return 0.0f; }
    float CommittedRayT() { return 0.0f; }
    float2 CandidateTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    float2 CommittedTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    bool CandidateTriangleFrontFace() { return false; }
    bool CommittedTriangleFrontFace() { return false; }
    uint CandidateInstanceID() { return 0u; }
    uint CommittedInstanceID() { return 0u; }
    uint CandidateInstanceIndex() { return 0u; }
    uint CommittedInstanceIndex() { return 0u; }
    uint CandidateInstanceContributionToHitGroupIndex() { return 0u; }
    uint CommittedInstanceContributionToHitGroupIndex() { return 0u; }
    uint CandidateGeometryIndex() { return 0u; }
    uint CommittedGeometryIndex() { return 0u; }
    uint CandidatePrimitiveIndex() { return 0u; }
    uint CommittedPrimitiveIndex() { return 0u; }
    float3x4 CommittedObjectToWorld3x4() { return float3x4(1,0,0,0, 0,1,0,0, 0,0,1,0); }
    float3x4 CandidateObjectToWorld3x4() { return float3x4(1,0,0,0, 0,1,0,0, 0,0,1,0); }
    float3 WorldRayOrigin() { return float3(0.0f, 0.0f, 0.0f); }
    float3 WorldRayDirection() { return float3(0.0f, 0.0f, 0.0f); }
    float RayTMin() { return 0.0f; }
    uint RayFlags() { return 0u; }
};
#endif
"#;

/// Rewrites ray-tracing HLSL declarations/RayQuery usages to clean no-op stubs when needed.
fn strip_rt_hlsl(source: &str) -> Option<String> {
    if !source.contains("RaytracingAccelerationStructure") && !source.contains("RayQuery") {
        return None;
    }
    let mut out = String::with_capacity(source.len() + NO_RT_SHIM.len() + 64);
    out.push_str(NO_RT_SHIM);
    for line in source.lines() {
        let t = line.trim();
        let clean = t.strip_prefix("uniform ").unwrap_or(t).trim_start();
        if let Some(rest) = clean.strip_prefix("RaytracingAccelerationStructure")
            && rest.chars().next().is_some_and(char::is_whitespace)
        {
            if let Some(ident) = rest.split_whitespace().next() {
                let ident = ident.trim_end_matches(';');
                if t.contains(": register(") {
                    out.push_str(&format!("static const uint {ident} = 0u;\n"));
                    continue;
                }
                if t.contains("ResourceDescriptorHeap[") {
                    out.push_str(&format!("uint {ident} = 0u;\n"));
                    continue;
                }
            }
        }
        // Replace RayQuery<...> and any remaining RaytracingAccelerationStructure parameter types.
        let mut s = line.replace("RaytracingAccelerationStructure", "uint");
        while let Some(pos) = s.find("RayQuery") {
            let after = &s[pos + "RayQuery".len()..];
            let trimmed = after.trim_start();
            if let Some(open) = trimmed.strip_prefix('<')
                && let Some(close) = open.find('>')
            {
                let end = s.len() - open.len() + close + 1;
                s.replace_range(pos..end, "LarpNoRtRayQuery");
            } else {
                break;
            }
        }
        out.push_str(&s);
        out.push('\n');
    }
    Some(out)
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
    heap_size: Option<u32>,
    opt_flag: &str,
    extra: CompileExtra<'_>,
) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let mut command = Command::new(dxc);
    command.args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", opt_flag, "-Qstrip_reflect", "-Qstrip_debug"]);
    if let Some(size) = heap_size {
        // No -validator-version pin: dxc 1.8 (the current Windows SDK) rejects
        // 1.9, and the DXIL it emits is what every existing replacement uses.
        command.arg(format!("-DLARP_VIEW_HEAP_SIZE={size}u"));
    }
    if extra.no_rt {
        command.arg("-DLARP_NO_RT");
    }
    if let Some(inc) = extra.include_dir {
        command.arg("-I").arg(inc);
    }
    let run = command
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn parallel_jobs() -> usize {
    if let Ok(val) = std::env::var("LARP_DXC_JOBS")
        && let Ok(n) = val.trim().parse::<usize>()
    {
        return n.clamp(1, 16);
    }
    std::thread::available_parallelism().map_or(2, |n| n.get().min(4))
}

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    let nort_src_dir = repo.join("target").join("shader-replace-src-nort");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=LARP_DXC_JOBS");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    std::fs::create_dir_all(&nort_src_dir).unwrap_or_else(|e| panic!("{}: {e}", nort_src_dir.display()));
    let mut include = None;
    newest_include(&shaders, &mut include);
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<(PathBuf, PathBuf, &'static str, Option<u32>, &'static str, bool)> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let uses_layout = source.lines().any(|line| line.trim() == "#include \"view_heap_layout.hlsli\"");
        let needs_nvidia_od = name == "191ecaed66eea3b1.compute";
        let nort_hlsl = strip_rt_hlsl(&source).map(|rewritten| {
            let p = nort_src_dir.join(format!("{name}.hlsl"));
            let unchanged = std::fs::read_to_string(&p).is_ok_and(|cur| cur == rewritten);
            if !unchanged {
                std::fs::write(&p, rewritten).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            }
            p
        });
        let variants: Vec<(PathBuf, Option<u32>, &str, Option<&PathBuf>)> = [
            (out.clone(), uses_layout.then_some(1_000_000), "-O3", None),
        ]
        .into_iter()
        .chain(uses_layout.then(|| (out.join("heap-2097152"), Some(2_097_152), "-O3", None)))
        .chain(needs_nvidia_od.then(|| (out.join("nvidia-od"), uses_layout.then_some(1_000_000), "-Od", None)))
        .chain((needs_nvidia_od && uses_layout).then(|| {
            (out.join("nvidia-od").join("heap-2097152"), Some(2_097_152), "-Od", None)
        }))
        .chain(nort_hlsl.as_ref().map(|p| {
            (out.join("no-rt"), uses_layout.then_some(1_000_000), "-O3", Some(p))
        }))
        .chain(nort_hlsl.as_ref().filter(|_| uses_layout).map(|p| {
            (out.join("no-rt").join("heap-2097152"), Some(2_097_152), "-O3", Some(p))
        }))
        .collect();
        for (dir, heap_size, opt_flag, nort_path) in variants {
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let to = dir.join(format!("{name}.dxil"));
            let src_path = nort_path.unwrap_or(path);
            let src_time = modified(src_path).max(from);
            if modified(&to).is_some_and(|made| Some(made) >= src_time && Some(made) >= include) {
                continue;
            }
            jobs.push((src_path.to_path_buf(), to, profile, heap_size, opt_flag, nort_path.is_some()));
        }
    }
    if !jobs.is_empty() {
        let compiler = dxc();
        // Keep large compute shaders (e.g. >150 KiB such as 191ecaed66eea3b1)
        // serialized so peak compiler RAM never stacks across parallel workers (#249).
        const HEAVY_SHADER_BYTES: u64 = 150 * 1024;
        let (serial_jobs, parallel_jobs_list): (Vec<_>, Vec<_>) = jobs
            .into_iter()
            .partition(|(from, _, _, _, _, _)| std::fs::metadata(from).is_ok_and(|m| m.len() > HEAVY_SHADER_BYTES));
        for (from, to, profile, heap_size, opt_flag, no_rt) in serial_jobs {
            let extra = CompileExtra { include_dir: no_rt.then_some(sources.as_path()), no_rt };
            if let Err(e) = compile(&compiler, &from, &to, profile, heap_size, opt_flag, extra) {
                failed.push(e);
            }
        }
        if !parallel_jobs_list.is_empty() {
            let workers = parallel_jobs().min(parallel_jobs_list.len());
            let next = AtomicUsize::new(0);
            let compile_failed = Mutex::new(Vec::new());
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(ref from, ref to, profile, heap_size, opt_flag, no_rt)) =
                                parallel_jobs_list.get(index)
                            else {
                                break;
                            };
                            let extra = CompileExtra { include_dir: no_rt.then_some(sources.as_path()), no_rt };
                            if let Err(e) = compile(&compiler, from, to, profile, heap_size, opt_flag, extra) {
                                compile_failed.lock().unwrap().push((index, e));
                            }
                        }
                    });
                }
            });
            let mut compile_failed = compile_failed.into_inner().unwrap();
            compile_failed.sort_by_key(|(index, _)| *index);
            failed.extend(compile_failed.into_iter().map(|(_, e)| e));
        }
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}
