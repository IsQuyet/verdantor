//! 仅由合同测试临时编译的受控子进程，不进入产品构建。

use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{self, Command},
    thread,
    time::{Duration, Instant},
};

fn main() {
    let executable = env::current_exe().unwrap();
    let root = executable.parent().unwrap();
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|arg| arg == "--descendant") {
        for _ in 0..3000 {
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(root.join("heartbeat"))
                .unwrap();
            writeln!(file, "alive").unwrap();
            thread::sleep(Duration::from_millis(20));
        }
        return;
    }
    if args.first().is_some_and(|arg| arg == "--outer-normal") {
        println!("watchdog normal stdout");
        eprintln!("watchdog normal stderr");
        return;
    }
    if args.first().is_some_and(|arg| arg == "--outer-descendant") {
        println!("watchdog descendant stdout");
        eprintln!("watchdog descendant stderr");
        Command::new(&executable)
            .arg("--descendant")
            .spawn()
            .unwrap();
        wait_for(&root.join("heartbeat"));
        return;
    }
    if args.first().is_some_and(|arg| arg == "--outer-hang") {
        println!("watchdog hanging stdout");
        eprintln!("watchdog hanging stderr");
        Command::new(&executable)
            .arg("--descendant")
            .spawn()
            .unwrap();
        wait_for(&root.join("heartbeat"));
        loop {
            thread::sleep(Duration::from_secs(1));
        }
    }
    let mode = fs::read_to_string(root.join("mode")).unwrap();
    match executable.file_stem().unwrap().to_str().unwrap() {
        "git" => git(root, &args, &mode),
        "rustc" => println!("rustc fixture\nhost: x86_64-pc-windows-msvc"),
        "cargo" => cargo(root, &args, &mode),
        "app" => app(root, &args, &mode),
        "capture" => capture(root, &args, &mode),
        "export" => export(root, &args, &mode),
        role => panic!("unknown fixture role {role}"),
    }
}

fn git(root: &Path, args: &[String], mode: &str) {
    let changed = root.join("build-invoked").exists();
    match args.first().map(String::as_str) {
        Some("rev-parse") => println!(
            "{}",
            if changed && mode == "metadata-only-change" {
                "fixture-new-head"
            } else {
                "fixture-head"
            }
        ),
        Some("status") => {
            if changed && matches!(mode, "source-changed" | "metadata-only-change") {
                println!(" M fixture-source.rs");
            }
        }
        Some("ls-files") => {
            print!("{}\0", root.join("client/source.rs").display());
            if !changed && mode == "metadata-only-change" {
                print!(
                    "{}\0",
                    root.join("client/deleted-from-working-tree.rs").display()
                );
            }
        }
        _ => process::exit(2),
    }
}

fn cargo(root: &Path, args: &[String], mode: &str) {
    match args.first().map(String::as_str) {
        Some("metadata") => {
            println!(
                "{{\"packages\":[{{\"id\":\"sys\",\"name\":\"tracy-client-sys\",\"version\":\"1.2.3\",\"manifest_path\":{},\"source\":null}},{{\"id\":\"bevy\",\"name\":\"bevy_internal\",\"version\":\"1.0.0\",\"manifest_path\":{},\"source\":null}}]}}",
                quote(&root.join("sys/Cargo.toml").to_string_lossy()),
                quote(&root.join("bevy/Cargo.toml").to_string_lossy())
            );
        }
        Some("tree") => {
            println!("client v0.1.0|\nbevy_internal v1.0.0|");
            if args.iter().any(|arg| arg == "--features") {
                println!(
                    "tracy-client-sys v1.2.3|enable\nbevy_log v1.0.0|tracing-tracy\nbevy_render v1.0.0|tracing-tracy"
                );
                println!(
                    "bevy_new v1.0.0|{}",
                    if mode == "coverage-missing" {
                        ""
                    } else {
                        "trace"
                    }
                );
            }
        }
        Some("build" | "test") => {
            fs::write(root.join("build-invoked"), "yes").unwrap();
            if mode == "source-changed" {
                fs::write(root.join("client/source.rs"), "source B").unwrap();
            }
            let test = args[0] == "test";
            println!(
                "{{\"reason\":\"compiler-artifact\",\"package_id\":\"path+file:///fixture#client@0.1.0\",\"manifest_path\":{},\"target\":{{\"name\":\"verdantor\",\"kind\":[\"bin\"]}},\"profile\":{{\"test\":{test}}},\"features\":[\"profiling\"],\"executable\":{}}}",
                quote(&root.join("client/Cargo.toml").to_string_lossy()),
                quote(&root.join(exe("app")).to_string_lossy())
            );
        }
        _ => process::exit(2),
    }
}

fn app(root: &Path, args: &[String], mode: &str) {
    if args == ["--profiling-contract"] {
        println!(
            "{{\"schema_version\":1,\"profiling_compiled\":true,\"memory_compiled\":false,\"detailed_compiled\":false,\"environment\":{{\"capture_id\":\"FIXTURE_CAPTURE_ID\",\"connect_wait_ms\":\"FIXTURE_CONNECT_WAIT\",\"max_connect_wait_ms\":60000}},\"markers\":{{\"begin\":\"fixture.begin\",\"end\":\"fixture.end\",\"identity\":\"fixture.identity\"}},\"identity_interval_ms\":100,\"cpu_scenario_test\":\"fixture::cpu\",\"walk_scenario_test\":\"fixture::walk\",\"gpu_scenario_test\":\"fixture::gpu\",\"gpu_timeline_alignment\":\"fixture\"}}"
        );
        return;
    }
    if args == ["--list", "--format", "terse"] {
        if mode == "missing-scenario-test" {
            println!("fixture::other: test");
        } else {
            println!("fixture::cpu: test\nfixture::gpu: test\nfixture::walk: test");
        }
        return;
    }
    fs::write(
        root.join("inherited-rust-log"),
        env::var("RUST_LOG").unwrap_or_else(|_| "<unset>".into()),
    )
    .unwrap();
    let id = env::var("FIXTURE_CAPTURE_ID")
        .unwrap_or_else(|_| "00000000-0000-0000-0000-000000000007".into());
    fs::write(root.join("state"), format!("{id}\n{}", process::id())).unwrap();
    if matches!(mode, "descendant" | "descendant-timeout") {
        Command::new(env::current_exe().unwrap())
            .arg("--descendant")
            .spawn()
            .unwrap();
        wait_for(&root.join("heartbeat"));
    }
    if mode == "attached" {
        loop {
            thread::sleep(Duration::from_secs(1));
        }
    }
    let wait = Duration::from_millis(env::var("FIXTURE_CONNECT_WAIT").unwrap().parse().unwrap());
    let started = Instant::now();
    while !root.join("connected").exists() {
        if started.elapsed() >= wait {
            eprintln!("fixture: application handshake timed out");
            process::exit(8);
        }
        thread::sleep(Duration::from_millis(10));
    }
    if mode == "buffered-collector" {
        thread::sleep(Duration::from_millis(900));
    }
    if matches!(
        mode,
        "runtime-timeout" | "collector-interrupted" | "attached" | "descendant-timeout"
    ) {
        thread::sleep(Duration::from_secs(60));
    }
    if mode == "stdout-heavy" {
        let payload = vec![b'x'; 1024 * 1024];
        io::stdout().write_all(&payload).unwrap();
        io::stderr().write_all(&payload).unwrap();
    }
    fs::write(root.join("done"), "done").unwrap();
    if mode == "app-nonzero" {
        process::exit(9);
    }
}

fn capture(root: &Path, args: &[String], mode: &str) {
    if args == ["--help"] {
        println!(
            "tracy-capture {} / fixture\nUsage: -o -a -p -s -m",
            if mode == "version-mismatch" {
                "9.8.7"
            } else {
                "2.3.4"
            }
        );
        process::exit(1);
    }
    let output = option(args, "-o");
    if mode == "connection-timeout" {
        thread::sleep(Duration::from_secs(60));
    }
    if mode != "buffered-collector" {
        println!("Connecting to 127.0.0.1...\nTimer resolution: 1 ns");
        io::stdout().flush().unwrap();
    }
    if mode == "buffered-collector" {
        thread::sleep(Duration::from_millis(400));
    }
    fs::write(root.join("connected"), "yes").unwrap();
    if mode == "collector-interrupted" {
        thread::sleep(Duration::from_millis(150));
        process::exit(7);
    }
    wait_for(&root.join("state"));
    if mode == "attached" {
        let seconds = option(args, "-s").to_string_lossy().parse::<u64>().unwrap();
        thread::sleep(Duration::from_secs(seconds));
    } else {
        wait_for(&root.join("done"));
        thread::sleep(Duration::from_millis(100));
    }
    if mode == "finish-timeout" {
        thread::sleep(Duration::from_secs(60));
    }
    if mode == "write-failure" {
        fs::create_dir(&output).unwrap();
        eprintln!("fixture: disk write denied");
        process::exit(3);
    }
    fs::write(
        &output,
        if mode == "corrupt-trace" {
            "broken"
        } else {
            "fixture-trace"
        },
    )
    .unwrap();
    if mode == "buffered-collector" {
        println!("Connecting to 127.0.0.1...\nTimer resolution: 1 ns");
    }
    println!("Saving trace... done!\nTrace size 13 bytes");
}

fn export(root: &Path, args: &[String], mode: &str) {
    if args == ["--help"] {
        println!(
            "tracy-csvexport 2.3.4 / fixture\n--unwrap --gpu --messages --plot --filter --sep"
        );
        return;
    }
    if mode == "export-nonzero" {
        eprintln!("fixture export error");
        process::exit(4);
    }
    let separator = &args[args.iter().position(|arg| arg == "-s").unwrap() + 1];
    assert_eq!(separator, "\t");
    let trace = args.last().unwrap();
    if fs::read_to_string(trace).ok().as_deref() != Some("fixture-trace") {
        process::exit(5);
    }
    if args.iter().any(|arg| arg == "-m") {
        println!("MessageName{separator}total_ns");
        if mode == "malformed-csv" {
            println!("broken{separator}not-a-number");
            return;
        }
        let state = fs::read_to_string(root.join("state")).unwrap();
        let (id, pid) = state.split_once('\n').unwrap();
        println!("fixture.begin, capture_id = {id}, pid = {pid}{separator}1");
        println!("fixture.identity, capture_id = {id}, pid = {pid}{separator}2");
        if mode == "attached" {
            println!("fixture.identity, capture_id = {id}, pid = {pid}{separator}2000000002");
            return;
        }
        let outcome = if mode == "app-nonzero" {
            "failed"
        } else {
            "succeeded"
        };
        println!("fixture.end, capture_id = {id}, outcome = {outcome}{separator}3");
    } else if args.iter().any(|arg| arg == "-g") {
        println!(
            "name{separator}src_file{separator}Time from start of program{separator}GPU execution time\nopaque{separator}fixture.rs{separator}1{separator}{}",
            if mode == "zero-gpu" { 0 } else { 2 }
        );
    } else {
        let value = match mode {
            "missing-association" => "",
            "tab-collision" => "ticket=1\tunexpected",
            _ => "\"quoted\" ticket=1, batch={first:1, second:2}",
        };
        println!(
            "name{separator}src_file{separator}src_line{separator}ns_since_start{separator}exec_time_ns{separator}thread{separator}value\nfixture.zone{separator}fixture.rs{separator}1{separator}1{separator}2{separator}worker{separator}{value}"
        );
        if args.iter().any(|arg| arg == "-p") {
            println!(
                "fixture.plot{separator}{separator}{separator}3{separator}{separator}{separator}1.5"
            );
        }
    }
}

fn option(args: &[String], key: &str) -> PathBuf {
    PathBuf::from(&args[args.iter().position(|arg| arg == key).unwrap() + 1])
}

fn wait_for(path: &Path) {
    let started = Instant::now();
    while !path.exists() {
        if started.elapsed() > Duration::from_secs(30) {
            process::exit(8);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn exe(name: &str) -> String {
    format!("{name}{}", env::consts::EXE_SUFFIX)
}

fn quote(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}
