// main.swift — Soul-TTY macOS voice-processing helper entry point。
//
// 协议:
//   1. 创建 /tmp/soul-tty-audio.sock Unix domain socket,listen(1)
//   2. accept → 客户端连上
//   3. 等 Python 发 START → 启动 AudioEngine
//   4. capture tap 收到 AEC-clean PCM → 发 CAPTURE_PCM 回 Python
//   5. 主循环读 Python 消息:PLAYBACK_PCM / STOP / PING / SET_GAIN
//   6. STOP 收到或 socket 断开 → 关 engine,清 socket,退出
//
// 修复:capture tap callback 不再直接写 socket(可能导致 partial frame 破坏协议)。
// 改成 bounded queue + writer thread,确保每条消息完整写入。
//
// Python 协议镜像: src/soul_tty/audio/io/macos_voice.py。

import AVFoundation
import Foundation

#if canImport(Darwin)
import Darwin
#endif

@available(macOS 13.0, *)
final class Helper {
    let socketPath: String
    var listenFd: Int32 = -1
    var clientFd: Int32 = -1
    var engine: AudioEngine?
    var stats = Stats()
    let lock = NSLock()
    let socketWriteLock = NSLock()

    // capture queue + writer thread(使用 NSCondition 事件驱动，0 空唤醒，无 usleep 抖动)
    private let captureQueue: DispatchQueue
    private let captureQueueMax = 8
    private var captureBuffer: [Data] = []
    private var captureHead = 0
    private var shuttingDown = false
    private let captureCondition = NSCondition()

    init(socketPath: String) {
        self.socketPath = socketPath
        self.captureQueue = DispatchQueue(
            label: "soul-tty-capture-writer",
            qos: .userInitiated
        )
    }

    func run() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: socketPath) {
            try fm.removeItem(atPath: socketPath)
        }

        listenFd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard listenFd >= 0 else { try throwHelperErr("socket") }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let maxSunPath = MemoryLayout.size(ofValue: addr.sun_path)
        let utf8Bytes = Array(socketPath.utf8)
        guard utf8Bytes.count < maxSunPath else {
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(ENAMETOOLONG),
                userInfo: [NSLocalizedDescriptionKey: "socket path too long: \(socketPath)"]
            )
        }
        let pathBytes = utf8Bytes + [UInt8](repeating: 0, count: maxSunPath - utf8Bytes.count)
        withUnsafeMutableBytes(of: &addr.sun_path) { dst in
            pathBytes.withUnsafeBytes { src in
                dst.copyBytes(from: UnsafeRawBufferPointer(start: src.baseAddress,
                                                          count: pathBytes.count))
            }
        }
        let bindOK = withUnsafePointer(to: &addr) { ptr -> Int32 in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                bind(listenFd, sa, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bindOK >= 0 else { try throwHelperErr("bind") }
        guard listen(listenFd, 1) >= 0 else { try throwHelperErr("listen") }

        fputs("[macos-voice-io] listening at \(socketPath)\n", stderr)
        fflush(stderr)

        clientFd = accept(listenFd, nil, nil)
        guard clientFd >= 0 else { try throwHelperErr("accept") }
        fputs("[macos-voice-io] client connected\n", stderr)
        fflush(stderr)

        // 启 writer thread(capture tap 回调推送,writer 线程 blocking write)
        self.captureQueue.async { [weak self] in
            self?.captureWriterLoop()
        }

        // 阻塞消息循环。STOP / EOF → 退出。
        defer {
            if let engine = self.engine {
                engine.stop()
            }
            captureCondition.lock()
            shuttingDown = true
            captureCondition.broadcast()
            captureCondition.unlock()
            if clientFd >= 0 {
                close(clientFd)
                clientFd = -1
            }
            if listenFd >= 0 {
                close(listenFd)
                listenFd = -1
            }
            try? fm.removeItem(atPath: socketPath)
            fputs("[macos-voice-io] shutdown complete\n", stderr)
        }
        try messageLoop()
    }

    // MARK: - Capture writer thread

    private func writeAllLocked(_ data: Data) -> Bool {
        let fd = clientFd
        guard fd >= 0 else { return false }
        var sent = 0
        while sent < data.count {
            let n = data.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return send(fd, base.advanced(by: sent), data.count - sent, 0)
            }
            if n < 0 {
                if errno == EINTR { continue }
                return false
            }
            if n == 0 {
                return false
            }
            sent += n
        }
        return true
    }

    /// writer 线程:事件驱动等待 bounded buffer 并通过 blocking write 写入 socket。
    private func captureWriterLoop() {
        while true {
            captureCondition.lock()
            while captureHead >= captureBuffer.count && !shuttingDown {
                captureCondition.wait()
            }
            if shuttingDown {
                captureCondition.unlock()
                return
            }
            let pcm = captureBuffer[captureHead]
            captureHead += 1
            if captureHead >= captureBuffer.count {
                captureBuffer.removeAll(keepingCapacity: true)
                captureHead = 0
            } else if captureHead >= 8 {
                captureBuffer.removeFirst(captureHead)
                captureHead = 0
            }
            captureCondition.unlock()

            socketWriteLock.lock()
            let ok = writeAllLocked(pcm)
            socketWriteLock.unlock()
            if !ok {
                fputs("[macos-voice-io] capture writer write error: \(String(cString: strerror(errno)))\n", stderr)
                return
            }
            lock.lock()
            stats.captureFrames += 1
            lock.unlock()
        }
    }

    // MARK: - Message loop

    /// 主循环:读消息 → 分发 → 处理 capture / playback / ping / stop。
    func messageLoop() throws {
        while true {
            let msg: Message
            do {
                msg = try Message.read(from: clientFd)
            } catch let proto as ProtocolError {
                // EOF 时干净退出,其它 protocol 错误上报。
                if case .unexpectedEOF = proto {
                    fputs("[macos-voice-io] client disconnected\n", stderr)
                    return
                }
                try sendError("protocol: \(proto)")
                throw proto
            }

            switch msg.type {
            case .start:
                try handleStart()
            case .stop:
                fputs("[macos-voice-io] STOP received\n", stderr)
                return
            case .ping:
                socketWriteLock.lock()
                do {
                    defer { socketWriteLock.unlock() }
                    try Message(type: .pong, payload: Data()).write(to: clientFd)
                }
                lock.lock()
                stats.pingCount += 1
                lock.unlock()
            case .playbackPCM:
                try handlePlayback(msg.payload)
            case .playbackFlush:
                engine?.flushPlayback()
                fputs("[macos-voice-io] PLAYBACK_FLUSH\n", stderr)
            case .capturePCM, .pong, .stats, .error, .playbackDrained:
                // 客户端不应发送这些,收到 → 上报 + 继续
                try sendError("unexpected message type 0x\(String(msg.type.rawValue, radix: 16))")
            }
        }
    }

    func handleStart() throws {
        // 幂等:START 来两次,第二次 no-op。
        if engine != nil {
            fputs("[macos-voice-io] START already applied, ignoring\n", stderr)
            return
        }
        let eng = try AudioEngine()
        try eng.installCaptureTap { [weak self] pcm, sr in
            self?.enqueueCapture(pcm: pcm, sampleRate: sr)
        }
        // 注册 playback drained 回调:携带已调度计数，防止 Python 端被迟到事件误清 playback_active
        eng.onPlaybackDrained = { [weak self] count in
            self?.sendPlaybackDrained(count: count)
        }
        try eng.start()
        self.engine = eng

        // 启动静音检测:给 engine 1.5 秒收集 tap 帧,如果 peak 始终 < 阈值则失败
        let checkStartup = { [weak self] in
            guard let self = self, let eng = self.engine else { return }
            if eng.isStartupSilent {
                let peak = eng.currentStartupPeak
                fputs("[macos-voice-io] FATAL: microphone capture is silent "
                      + "(peak=\(peak) after 30 frames)\n", stderr)
                // 用 error 消息通知 Python,不自己 exit(让 Python 做决策)
                try? self.sendError("microphone_capture_silent: "
                    + "启动后前 30 帧 peak=\(peak),怀疑麦克风静音/权限/设备占用")
            }
        }
        // 延迟 1.5 秒检查(30 帧 @ 30ms ≈ 1s,加 0.5 余量)
        DispatchQueue.global().asyncAfter(deadline: .now() + 1.5) {
            checkStartup()
        }

        fputs("[macos-voice-io] AudioEngine started, voice-processing=\(eng.voiceProcessingActive)\n",
              stderr)
        fflush(stderr)
    }

    /// Capture tap callback:把 PCM 推到 bounded buffer。
    /// 不直接写 socket(避免 audio render thread 阻塞 + partial frame 破坏协议)。
    func enqueueCapture(pcm: Data, sampleRate: Int) {
        // 头 4 bytes 写 sampleRate(留作将来多采样率扩展,commit 05 先固定 16k)。
        var payload = Data(capacity: 4 + pcm.count)
        var sr = UInt32(sampleRate).bigEndian
        withUnsafeBytes(of: &sr) { payload.append(contentsOf: $0) }
        payload.append(pcm)

        let encoded = Message(type: .capturePCM, payload: payload).encode()

        captureCondition.lock()
        let queuedCount = captureBuffer.count - captureHead
        if queuedCount < captureQueueMax {
            captureBuffer.append(encoded)
        } else {
            // 队列满:丢最旧
            captureHead += 1
            captureBuffer.append(encoded)
            if captureHead >= 8 {
                captureBuffer.removeFirst(captureHead)
                captureHead = 0
            }
            lock.lock()
            stats.droppedCaptureFrames += 1
            lock.unlock()
        }
        captureCondition.signal()
        captureCondition.unlock()
    }

    func handlePlayback(_ payload: Data) throws {
        guard let engine = self.engine else {
            try sendError("playback before START")
            return
        }
        // payload: [4 bytes uint32 BE sampleRate][int16 PCM]
        guard payload.count >= 4 else {
            try sendError("playback payload too short")
            return
        }
        let srBytes = payload.prefix(4)
        let sampleRate: UInt32 = (UInt32(srBytes[srBytes.startIndex]) << 24)
                                | (UInt32(srBytes[srBytes.startIndex + 1]) << 16)
                                | (UInt32(srBytes[srBytes.startIndex + 2]) << 8)
                                |  UInt32(srBytes[srBytes.startIndex + 3])
        let pcm = payload.subdata(in: 4..<payload.count)
        do {
            try engine.writePlayback(pcm, sampleRate: Int(sampleRate))
            lock.lock()
            stats.playbackFrames += 1
            stats.playbackBytes += UInt64(pcm.count)
            lock.unlock()
        } catch {
            try sendError("writePlayback: \(error)")
        }
    }

    /// payload: [1 byte type byte][varies]。SET_GAIN=0x10 in payload(预留,本 commit 不接)。
    /// 当前 commit 仅实现播放 / capture,所以 SET_GAIN 不解析;留空函数。
    func sendError(_ text: String) throws {
        let msg = Message(type: .error, payload: Data(text.utf8))
        socketWriteLock.lock()
        defer { socketWriteLock.unlock() }
        try msg.write(to: clientFd)
    }

    func sendPlaybackDrained(count: UInt32) {
        var payload = Data(capacity: 4)
        var beCount = count.bigEndian
        withUnsafeBytes(of: &beCount) { payload.append(contentsOf: $0) }
        let msg = Message(type: .playbackDrained, payload: payload).encode()
        socketWriteLock.lock()
        let _ = writeAllLocked(msg)
        socketWriteLock.unlock()
    }
}

@available(macOS 13.0, *)
struct Stats {
    var captureFrames: UInt64 = 0
    var playbackFrames: UInt64 = 0
    var playbackBytes: UInt64 = 0
    var droppedCaptureFrames: UInt64 = 0
    var pingCount: UInt64 = 0

    var json: String {
        return """
        {"capture_frames":\(captureFrames),"playback_frames":\(playbackFrames),\
        "playback_bytes":\(playbackBytes),"dropped_capture_frames":\(droppedCaptureFrames),\
        "ping_count":\(pingCount)}
        """
    }
}

@available(macOS 13.0, *)
func throwHelperErr(_ op: String) throws -> Never {
    fputs("[macos-voice-io] \(op) failed: \(String(cString: strerror(errno)))\n",
          stderr)
    throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
}

@available(macOS 13.0, *)
func main() throws {
    // 忽略 SIGPIPE，避免客户端意外断开时直接杀进程而跳过引擎停止与 socket 清理。
    signal(SIGPIPE, SIG_IGN)
    let path = ProcessInfo.processInfo.environment["SOUL_TTY_AUDIO_SOCK"]
        ?? "/tmp/soul-tty-audio.sock"
    let helper = Helper(socketPath: path)
    try helper.run()
}

if #available(macOS 13.0, *) {
    do {
        try main()
    } catch {
        fputs("[macos-voice-io] fatal: \(error)\n", stderr)
        exit(1)
    }
} else {
    fputs("[macos-voice-io] requires macOS 13+\n", stderr)
    exit(1)
}