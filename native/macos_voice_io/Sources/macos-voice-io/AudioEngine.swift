// AudioEngine.swift — AVAudioEngine + setVoiceProcessingEnabled + tap + playback。
//
// Apple 官方约束:
// - ``AVAudioIONode.setVoiceProcessingEnabled(true)`` 主要用于 echo cancellation / VoIP。
// - voice-processing 必须在 ``engine`` 停止状态下配置,不能在运行时动态切换。
// - input/output 两端需要处于 voice-processing mode 才能互相配合(AEC 需要 playback reference)。
//
// 启动顺序(修复:VPIO 必须在 format/graph 查询之前开启):
//   1. 实例化 AVAudioEngine
//   2. 检查麦克风权限
//   3. engine.inputNode.setVoiceProcessingEnabled(true)  ← 必须停机状态,在 I/O 节点切换之前
//   4. VPIO 开启后再查 input/output format(voice-processing 可能改变 format)
//   5. 接 playerNode → mainMixer
//   6. 在 inputNode 上 install tap(取 AEC-clean PCM)
//   7. engine.prepare() → engine.start()
//   8. playerNode.play()
//
// 播放路径:int16 PCM(int24 / 48 k 任意)→ resample 到 mainMixer 格式 → playerNode.scheduleBuffer
// 采集路径:inputNode tap(float 48k stereo)→ resample 到 16 k mono int16 → callback 上抛 Python

import AVFoundation
import Foundation

@available(macOS 13.0, *)
enum AudioEngineError: Error, CustomStringConvertible {
    case voiceProcessingUnavailable
    case voiceProcessingConfigFailed(String)
    case engineStartFailed(String)
    case tapInstallFailed
    case tapAlreadyInstalled
    case tapNotInstalled
    case microphonePermissionDenied

    var description: String {
        switch self {
        case .voiceProcessingUnavailable:
            return "AVAudioEngine.setVoiceProcessingEnabled 不可用(可能不在 macOS 13+)"
        case .voiceProcessingConfigFailed(let s):
            return "voice-processing 配置失败:\(s)"
        case .engineStartFailed(let s):
            return "engine.start() 失败:\(s)"
        case .tapInstallFailed:
            return "inputNode.installTap 失败"
        case .tapAlreadyInstalled:
            return "tap 已存在,先 removeCaptureTap"
        case .tapNotInstalled:
            return "tap 未安装"
        case .microphonePermissionDenied:
            return "麦克风权限被拒绝,请在系统设置 → 隐私与安全性 → 麦克风 中授权"
        }
    }
}

@available(macOS 13.0, *)
final class AudioEngine {

    /// 把 int16 mono PCM → engine 兼容 buffer 的目标格式(mainMixer 输出格式)。
    /// 大多数 macOS 默认设备是 48 kHz float32。
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let captureFormat: AVAudioFormat
    private var playbackFormat: AVAudioFormat!

    private var captureHandler: ((Data, Int) -> Void)?
    private let captureHandlerLock = NSLock()
    private var tapInstalled = false
    private(set) var voiceProcessingActive = false

    // 持久化重采样器与临时单声道缓冲，避免在实时音频回调里每 30ms 重建 AVAudioConverter
    private var captureMonoFormat: AVAudioFormat?
    private var captureMonoBuffer: AVAudioPCMBuffer?
    private var captureResampler: StreamingResampler?
    private var playbackResampler: StreamingResampler?
    private var playbackResamplerRate: Int = 0
    private let playbackResamplerLock = NSLock()
    private var configChangeObserver: NSObjectProtocol?

    // 启动静音检测
    private(set) var startupPeak: Float = 0
    private var startupFrames = 0
    private let startupSilentThreshold: Float = 0.00001
    private let startupMaxFrames = 30
    // 播放生命周期追踪(commit 07+ fix)
    private var pendingPlaybackBuffers = 0
    private var playbackScheduledSinceFlush: UInt32 = 0
    private let pendingPlaybackLock = NSLock()
    private var playbackGeneration: UInt64 = 0
    var onPlaybackDrained: ((UInt32) -> Void)?

    init() throws {
        // 1) 检查麦克风权限
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            fputs("[AudioEngine] microphone permission=authorized\n", stderr)
        case .denied, .restricted:
            fputs("[AudioEngine] microphone permission=denied/restricted\n", stderr)
            throw AudioEngineError.microphonePermissionDenied
        case .notDetermined:
            fputs("[AudioEngine] microphone permission=notDetermined, requesting...\n", stderr)
            // 同步请求权限(用户可能在启动时看到弹窗)
            let sem = DispatchSemaphore(value: 0)
            var granted = false
            AVCaptureDevice.requestAccess(for: .audio) { ok in
                granted = ok
                sem.signal()
            }
            sem.wait()
            if !granted {
                throw AudioEngineError.microphonePermissionDenied
            }
            fputs("[AudioEngine] microphone permission granted\n", stderr)
        @unknown default:
            break
        }

        // capture 16 kHz int16 mono —— 给 Python 端的固定契约。
        self.captureFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16_000,
            channels: 1,
            interleaved: true
        )!

        // 2) 先开启 voice-processing(必须在 engine 停机、format 查询之前)
        let aecEnabled = ProcessInfo.processInfo.environment["SOUL_TTY_AEC"] != "0"
        if aecEnabled {
            let input = engine.inputNode
            do {
                try input.setVoiceProcessingEnabled(true)

                guard input.isVoiceProcessingEnabled else {
                    throw AudioEngineError.voiceProcessingConfigFailed(
                        "input voice-processing not active after enable"
                    )
                }

                // 确保 input 不 mute(默认可能 mute 了)
                input.isVoiceProcessingInputMuted = false

                voiceProcessingActive = true
                fputs("[AudioEngine] voice-processing enabled\n", stderr)
            } catch {
                throw AudioEngineError.voiceProcessingConfigFailed(String(describing: error))
            }
        } else {
            fputs("[AudioEngine] voice-processing DISABLED (SOUL_TTY_AEC=0)\n", stderr)
        }

        // 3) VPIO 切换后先 prepare(初始化 audio units,让 format 有效)
        engine.prepare()

        // 4) 再查 format(VPIO 可能改变 I/O format)
        let input = engine.inputNode
        playbackFormat = engine.mainMixerNode.outputFormat(forBus: 0)
        let inputFormat = input.outputFormat(forBus: 0)
        fputs("[AudioEngine] post-VPIO input=\(inputFormat) playbackFormat=\(playbackFormat!)\n", stderr)

        // 5) 最后才构造播放 graph
        engine.attach(playerNode)
        engine.connect(playerNode, to: engine.mainMixerNode, format: playbackFormat)

        // 6) 监听音频硬件配置变化（插拔耳机 / 切换蓝牙设备）并尝试自动恢复引擎
        configChangeObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: nil
        ) { [weak self] _ in
            self?.handleConfigurationChange()
        }
    }

    deinit {
        if let observer = configChangeObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    private func handleConfigurationChange() {
        fputs("[AudioEngine] AVAudioEngineConfigurationChange detected, attempting restart\n", stderr)
        playbackResamplerLock.lock()
        playbackResampler?.reset()
        playbackResampler = nil
        playbackResamplerRate = 0
        playbackResamplerLock.unlock()
        captureResampler?.reset()
        if !engine.isRunning {
            do {
                engine.prepare()
                try engine.start()
                playerNode.play()
                fputs("[AudioEngine] restarted after configuration change\n", stderr)
            } catch {
                fputs("[AudioEngine] restart after configuration change failed: \(error)\n", stderr)
            }
        }
    }

    /// 注册 capture tap 的回调。tap 拿到的是 48 k float,与 ``captureFormat``
    /// 不匹配,因此内部复用持久化 ``StreamingResampler`` 转 16 k int16 mono。
    func installCaptureTap(_ handler: @escaping (Data, Int) -> Void) throws {
        if tapInstalled {
            throw AudioEngineError.tapAlreadyInstalled
        }
        captureHandlerLock.lock()
        captureHandler = handler
        captureHandlerLock.unlock()
        let input = engine.inputNode
        let hwFormat = input.outputFormat(forBus: 0)
        let monoFmt = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: hwFormat.sampleRate,
            channels: 1,
            interleaved: false
        )!
        self.captureMonoFormat = monoFmt
        self.captureMonoBuffer = AVAudioPCMBuffer(pcmFormat: monoFmt, frameCapacity: 4096)
        self.captureResampler = try StreamingResampler(from: monoFmt, to: captureFormat)

        // commit 07+ fix:VPIO 下 input 可能是多通道(9ch deinterleaved)。
        // tap 必须用 hwFormat 安装,但回调里手动提取第一个通道(麦克风)做重采样。
        let frames: AVAudioFrameCount = 1440
        input.installTap(onBus: 0, bufferSize: frames, format: hwFormat) { [weak self] buffer, _ in
            guard let self = self else { return }
            self.captureHandlerLock.lock()
            let currentHandler = self.captureHandler
            self.captureHandlerLock.unlock()
            guard let handler = currentHandler else { return }

            // 提取第一个通道的数据(麦克风通道)
            let chData = buffer.floatChannelData?[0]
            var peak: Float = 0
            let frameLength = Int(buffer.frameLength)
            if let ch = chData {
                for i in 0..<frameLength {
                    let v = abs(ch[i])
                    if v > peak { peak = v }
                }
            }
            self._trackStartupPeak(peak, frameLength: frameLength)

            self._tapFrames += 1
            if self.audioDebug && (self._tapFrames == 1 || self._tapFrames % 50 == 0) {
                fputs("[AudioEngine] tap frame=\(self._tapFrames) "
                      + "len=\(frameLength) peak=\(peak)\n", stderr)
                if let channels = buffer.floatChannelData {
                    var channelPeaks: [String] = []
                    for channel in 0..<Int(buffer.format.channelCount) {
                        var channelPeak: Float = 0
                        for i in 0..<frameLength {
                            channelPeak = max(channelPeak, abs(channels[channel][i]))
                        }
                        channelPeaks.append("ch\(channel)=\(channelPeak)")
                    }
                    fputs("[AudioEngine] channel peaks "
                          + channelPeaks.joined(separator: " ") + "\n", stderr)
                }
            }

            do {
                let pcm = try self._extractFirstChannel(buffer)
                if !pcm.isEmpty {
                    handler(pcm, 16_000)
                }
            } catch {
                fputs("[AudioEngine] capture extract failed: \(error)\n", stderr)
            }
        }
        fputs("[AudioEngine] hwFormat=\(hwFormat) ch=\(hwFormat.channelCount)\n", stderr)
        tapInstalled = true
    }

    /// 从多通道 ``AVAudioPCMBuffer`` 提取第一个通道(麦克风)并复用持久化重采样器转到 16k int16 mono。
    private func _extractFirstChannel(_ buffer: AVAudioPCMBuffer) throws -> Data {
        guard let chData = buffer.floatChannelData?[0] else { return Data() }
        let frameLength = buffer.frameLength
        guard frameLength > 0 else { return Data() }

        let sr = buffer.format.sampleRate
        if captureMonoFormat == nil || captureMonoFormat!.sampleRate != sr {
            let monoFmt = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sr,
                channels: 1,
                interleaved: false
            )!
            captureMonoFormat = monoFmt
            captureMonoBuffer = AVAudioPCMBuffer(
                pcmFormat: monoFmt,
                frameCapacity: max(4096, frameLength)
            )
            captureResampler = try StreamingResampler(from: monoFmt, to: captureFormat)
        }
        if captureMonoBuffer == nil || captureMonoBuffer!.frameCapacity < frameLength {
            captureMonoBuffer = AVAudioPCMBuffer(
                pcmFormat: captureMonoFormat!,
                frameCapacity: max(4096, frameLength)
            )
        }
        guard let monoFloat = captureMonoBuffer,
              let resampler = captureResampler else {
            return Data()
        }
        monoFloat.frameLength = frameLength
        if let dst = monoFloat.floatChannelData?[0] {
            memcpy(dst, chData, Int(frameLength) * MemoryLayout<Float>.size)
        }
        let resampled = try resampler.convert(monoFloat)
        guard resampled.frameLength > 0 else { return Data() }
        let srcList = resampled.audioBufferList.pointee
        guard let src = srcList.mBuffers.mData else { return Data() }
        let bytesPerFrame = Int(resampled.format.streamDescription.pointee.mBytesPerFrame)
        return Data(bytes: src, count: Int(resampled.frameLength) * bytesPerFrame)
    }

    func removeCaptureTap() throws {
        if !tapInstalled {
            throw AudioEngineError.tapNotInstalled
        }
        engine.inputNode.removeTap(onBus: 0)
        tapInstalled = false
        captureHandlerLock.lock()
        captureHandler = nil
        captureHandlerLock.unlock()
    }

    /// 启动 AVAudioEngine + player。
    func start() throws {
        engine.prepare()
        do {
            try engine.start()
        } catch {
            throw AudioEngineError.engineStartFailed(String(describing: error))
        }
        // playerNode 启动播放(否则 schedule 进去的 buffer 不出声)。
        playerNode.play()
    }

    func stop() {
        if tapInstalled {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        playerNode.stop()
        if engine.isRunning {
            engine.stop()
        }
    }

    /// 把 int16 mono PCM 推到扬声器。``sampleRate`` 任意(24k / 16k)，
    /// 内部复用持久化 ``StreamingResampler`` 重采样到 ``playbackFormat``。
    func writePlayback(_ pcm: Data, sampleRate: Int) throws {
        guard !pcm.isEmpty else { return }
        playbackResamplerLock.lock()
        let resampler: StreamingResampler
        do {
            if let existing = playbackResampler, playbackResamplerRate == sampleRate {
                resampler = existing
            } else {
                let srcFormat = AVAudioFormat(
                    commonFormat: .pcmFormatInt16,
                    sampleRate: Double(sampleRate),
                    channels: 1,
                    interleaved: true
                )!
                let created = try StreamingResampler(from: srcFormat, to: playbackFormat)
                playbackResampler = created
                playbackResamplerRate = sampleRate
                resampler = created
            }
        } catch {
            playbackResamplerLock.unlock()
            throw error
        }
        let buffer: AVAudioPCMBuffer
        let engineBuffer: AVAudioPCMBuffer
        do {
            buffer = try Resampler.int16PCMToBuffer(pcm, format: resampler.sourceFormat)
            engineBuffer = try resampler.convert(buffer)
        } catch {
            playbackResamplerLock.unlock()
            throw error
        }
        playbackResamplerLock.unlock()

        pendingPlaybackLock.lock()
        pendingPlaybackBuffers += 1
        playbackScheduledSinceFlush &+= 1
        let genAtSchedule = playbackGeneration
        let scheduledCount = playbackScheduledSinceFlush
        pendingPlaybackLock.unlock()

        guard engineBuffer.frameLength > 0 else {
            pendingPlaybackLock.lock()
            var fireCount: UInt32? = nil
            if playbackGeneration == genAtSchedule {
                pendingPlaybackBuffers = max(0, pendingPlaybackBuffers - 1)
                if pendingPlaybackBuffers == 0 {
                    fireCount = playbackScheduledSinceFlush
                }
            }
            pendingPlaybackLock.unlock()
            if let count = fireCount {
                onPlaybackDrained?(count)
            }
            return
        }

        playerNode.scheduleBuffer(engineBuffer, at: nil, options: [],
                                  completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self = self else { return }
            self.pendingPlaybackLock.lock()
            // 如果 flush 增加了 generation,这个 buffer 已无效
            if self.playbackGeneration != genAtSchedule {
                self.pendingPlaybackLock.unlock()
                return
            }
            self.pendingPlaybackBuffers -= 1
            let left = self.pendingPlaybackBuffers
            let drainedCount = self.playbackScheduledSinceFlush
            self.pendingPlaybackLock.unlock()
            if left == 0 {
                if self.audioDebug {
                    fputs("[AudioEngine] playback drained (count=\(drainedCount), sched=\(scheduledCount))\n", stderr)
                }
                self.onPlaybackDrained?(drainedCount)
            }
        }
    }

    /// 立即清空已调度但尚未播放的 buffer(打断时用)。
    /// 必须先递增 playbackGeneration 再 stop/reset，防止被取消的回调误触发 onPlaybackDrained。
    func flushPlayback() {
        pendingPlaybackLock.lock()
        playbackGeneration &+= 1
        pendingPlaybackBuffers = 0
        playbackScheduledSinceFlush = 0
        let gen = playbackGeneration
        pendingPlaybackLock.unlock()

        playbackResamplerLock.lock()
        playbackResampler?.reset()
        playbackResamplerLock.unlock()

        playerNode.stop()
        playerNode.reset()
        playerNode.play()
        fputs("[AudioEngine] playback flushed (gen=\(gen))\n", stderr)
    }

    /// 0.0 = 静音,1.0 = 原始音量,>1.0 可能爆音(系统会 clip)。
    func setPlaybackGain(_ value: Float) {
        engine.mainMixerNode.outputVolume = max(0.0, value)
    }

    /// 启动静音检测:累计前 30 个 tap 帧的 peak（加锁防数据竞争）。
    var isStartupSilent: Bool {
        _startupPeakLock.lock()
        defer { _startupPeakLock.unlock() }
        return startupFrames >= startupMaxFrames && startupPeak < startupSilentThreshold
    }

    var currentStartupPeak: Float {
        _startupPeakLock.lock()
        defer { _startupPeakLock.unlock() }
        return startupPeak
    }

    private var _tapFrames: Int = 0
    private var _startupPeakLock = NSLock()
    private let audioDebug = ProcessInfo.processInfo.environment["SOUL_TTY_AUDIO_DEBUG"] == "1"

    private func _trackStartupPeak(_ peak: Float, frameLength: Int) {
        _startupPeakLock.lock()
        startupFrames += 1
        if peak > startupPeak { startupPeak = peak }
        let framesNow = startupFrames
        let peakNow = startupPeak
        let silent = framesNow >= startupMaxFrames && peakNow < startupSilentThreshold
        _startupPeakLock.unlock()
        // 达到诊断阈值时打一条日志(只打一次)
        if silent && framesNow == startupMaxFrames {
            fputs("[AudioEngine] WARNING: startup silent detection triggered "
                  + "(peak=\(peakNow) < threshold=\(startupSilentThreshold) "
                  + "after \(startupMaxFrames) frames)\n", stderr)
        }
    }
}
