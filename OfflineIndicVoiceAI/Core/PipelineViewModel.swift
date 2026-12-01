//
//  PipelineViewModel.swift
//  OfflineIndicVoiceAI
//
//  Connects ModelAssetStore and VoicePipelineManager to the SwiftUI layer,
//  maintaining conversation history, live streaming telemetry, and dry-run simulation.
//

import Combine
import Foundation
import UIKit

public struct ConversationTurn: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let timestamp: Date
    public let userNativeTranscript: String
    public let assistantRomanisedText: String
    public let metrics: TurnLatencyMetrics?

    public init(
        id: UUID = UUID(),
        timestamp: Date = Date(),
        userNativeTranscript: String,
        assistantRomanisedText: String,
        metrics: TurnLatencyMetrics? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.userNativeTranscript = userNativeTranscript
        self.assistantRomanisedText = assistantRomanisedText
        self.metrics = metrics
    }
}

@MainActor
public final class PipelineViewModel: ObservableObject {
    @Published public private(set) var pipelineState: VoicePipelineState = .uninitialized
    @Published public private(set) var isUserSpeaking: Bool = false
    @Published public private(set) var liveUserTranscript: String = ""
    @Published public private(set) var liveAssistantText: String = ""
    @Published public private(set) var history: [ConversationTurn] = []
    @Published public private(set) var availableMemoryMB: Int = MemoryBudgetManager.availableMemoryMB()
    @Published public private(set) var lastMetrics: TurnLatencyMetrics?
    @Published public private(set) var replayingTurnID: UUID?
    @Published public var bannerErrorMessage: String?

    // MARK: - Teacher Interactive Mode State
    @Published public var teacherTopic: TeacherTopic = .greetings
    @Published public private(set) var teacherIsBusy: Bool = false
    @Published public private(set) var teacherIsSpeaking: Bool = false
    @Published public private(set) var teacherIsListening: Bool = false
    @Published public private(set) var teacherListeningLabel: String = ""
    @Published public private(set) var teacherLiveTranscript: String = ""
    @Published public private(set) var teacherCurrentLesson: TeacherTurnResult?
    @Published public private(set) var teacherLastEvaluation: TeacherPracticeEvaluation?
    @Published public private(set) var teacherLastLearnerInput: String = ""
    @Published public private(set) var teacherPracticeCount: Int = 0
    @Published public var teacherErrorMessage: String?

    private var teacherCaptureTask: Task<Void, Never>?
    private var teacherSpeechTask: Task<Void, Never>?
    private var teacherChallengeIndex: Int = 0
    private var teacherActivePairKey: String = ""

    // MARK: - Camera Vision Assistant State
    public let cameraController = CameraSessionController()
    @Published public var isCameraModeActive: Bool = false
    @Published public private(set) var capturedCameraImage: UIImage?
    @Published public private(set) var cameraIsBusy: Bool = false
    @Published public private(set) var cameraIsListening: Bool = false
    @Published public private(set) var cameraIsSpeaking: Bool = false
    @Published public private(set) var cameraLiveTranscript: String = ""
    @Published public private(set) var cameraQuestionText: String = ""
    @Published public private(set) var cameraAnswer: CameraAnswerResult?
    @Published public var cameraErrorMessage: String?

    private var cameraQuestionTask: Task<Void, Never>?
    private var cameraAnalyzeTask: Task<Void, Never>?
    private var cameraSpeechTask: Task<Void, Never>?

    public let assetStore: ModelAssetStore
    private var manager: VoicePipelineManager?
    private var cancellables = Set<AnyCancellable>()

    /// True if all native frameworks (`SherpaOnnx`, `LiteRTLM`, `onnxruntime`) are linked
    /// AND required weight files are present on disk.
    public var isRunningLiveWeights: Bool {
        #if (canImport(SherpaOnnx) || canImport(sherpa_onnx) || SHERPA_ONNX_ENABLED) && canImport(LiteRTLM) && (canImport(OnnxRuntimeBindings) || canImport(onnxruntime_objc) || canImport(onnxruntime))
        return assetStore.allRequiredAssetsInstalled
        #else
        return false
        #endif
    }

    public init(assetStore: ModelAssetStore) {
        self.assetStore = assetStore
        rebuildPipelineManager()
    }

    public func rebuildPipelineManager() {
        cancellables.removeAll()
        let currentManager = manager
        Task {
            await currentManager?.stopPipeline()
        }

        do {
            let config = assetStore.buildPipelineConfiguration()
            let newManager = try VoicePipelineManager(configuration: config)
            self.manager = newManager
            bind(to: newManager)
            bannerErrorMessage = nil
        } catch {
            bannerErrorMessage = error.localizedDescription
        }
    }

    public func applyLanguageAndModeChanges() {
        Haptics.tap()
        guard let manager else { return }
        let input = assetStore.inputLanguage
        let output = assetStore.outputLanguage
        let mode = assetStore.interactionMode
        Task {
            await manager.updateLanguageSettings(input: input, output: output, mode: mode)
        }
    }

    public func swapLanguages() {
        let currentIn = assetStore.inputLanguage
        let currentOut = assetStore.outputLanguage
        let nextIn = currentOut
        let nextOut = (currentIn == .auto) ? .english : currentIn
        assetStore.inputLanguageRaw = nextIn.rawValue
        assetStore.outputLanguageRaw = nextOut.rawValue
        applyLanguageAndModeChanges()
    }

    public func toggleListening() {
        Haptics.tap()
        guard let manager else {
            rebuildPipelineManager()
            return
        }

        Task {
            switch pipelineState {
            case .uninitialized, .pausedForMemoryPressure, .error:
                await manager.startPipeline()
            case .listening, .transcribing, .thinking, .speaking, .warmingModels:
                await manager.stopPipeline()
            }
        }
    }

    public func interruptSpeaking() {
        Haptics.impact()
        manager?.interruptAssistantTurn()
    }

    public func clearConversation() {
        Haptics.tap()
        history.removeAll()
        liveUserTranscript = ""
        liveAssistantText = ""
        lastMetrics = nil
    }

    public func deleteTurn(_ turn: ConversationTurn) {
        Haptics.tap()
        history.removeAll { $0.id == turn.id }
    }

    public func submitTypedTurn(_ rawText: String) {
        let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        Haptics.tap()
        guard let manager else {
            rebuildPipelineManager()
            return
        }
        let inputLang = assetStore.inputLanguage
        let outputLang = assetStore.outputLanguage
        let mode = assetStore.interactionMode
        let fallbackResp = Self.fallbackReply(for: outputLang, mode: mode)

        Task {
            await manager.updateLanguageSettings(input: inputLang, output: outputLang, mode: mode)
            await manager.runSampleTurn(
                nativeInput: text,
                fallbackRomanResponse: fallbackResp
            )
        }
    }

    /// Triggers a sample utterance matching ANY selected (Input -> Output) language pair and mode, speaking it aloud via Kokoro TTS.
    public func runMockSampleTurn() {
        Haptics.tap()
        guard let manager else {
            rebuildPipelineManager()
            return
        }
        let inputLang = assetStore.inputLanguage
        let outputLang = assetStore.outputLanguage
        let mode = assetStore.interactionMode

        let sampleInput = Self.samplePhrase(for: inputLang)
        let fallbackResp = Self.fallbackReply(for: outputLang, mode: mode)

        Task {
            await manager.updateLanguageSettings(input: inputLang, output: outputLang, mode: mode)
            await manager.runSampleTurn(
                nativeInput: sampleInput,
                fallbackRomanResponse: fallbackResp
            )
        }
    }

    public func replayTurn(_ turn: ConversationTurn) {
        Haptics.tap()
        guard let manager else { return }
        replayingTurnID = turn.id
        Task {
            await manager.replayResponse(turn.assistantRomanisedText)
            replayingTurnID = nil
        }
    }

    // MARK: - Interactive Teacher Session Actions

    public func openTeacherSession() {
        Haptics.tap()
        teacherLastEvaluation = nil
        teacherLastLearnerInput = ""
        teacherErrorMessage = nil
        let pairKey = "\(assetStore.inputLanguage.rawValue)->\(assetStore.outputLanguage.rawValue)"
        if teacherCurrentLesson == nil || teacherActivePairKey != pairKey {
            teacherActivePairKey = pairKey
            teacherChallengeIndex = 0
            loadInstantLessonAndSpeak(includeBilingualGuidance: true)
        }
    }

    public func selectTeacherTopic(_ topic: TeacherTopic) {
        Haptics.tap()
        teacherTopic = topic
        teacherChallengeIndex = 0
        teacherLastEvaluation = nil
        teacherLastLearnerInput = ""
        loadInstantLessonAndSpeak(includeBilingualGuidance: true)
    }

    public func nextTeacherChallenge() {
        Haptics.tap()
        teacherChallengeIndex += 1
        teacherLastEvaluation = nil
        teacherLastLearnerInput = ""
        loadInstantLessonAndSpeak(includeBilingualGuidance: false)
    }

    public func sendTeacherKnownText(_ rawText: String) {
        let clean = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        Haptics.tap()
        teacherLastLearnerInput = clean
        teacherLastEvaluation = nil
        requestTeacherTranslation(learnerInput: clean)
    }

    public func toggleTeacherMic(practicingTarget: Bool) {
        Haptics.tap()
        guard let manager else { return }

        if teacherIsListening {
            // Finish cleanly without cancelling so buffered VAD audio is flushed and returned intact.
            teacherListeningLabel = "Processing speech..."
            Task {
                await manager.finishTeacherCapture()
            }
            return
        }

        let previousSpeech = teacherSpeechTask
        teacherSpeechTask?.cancel()
        teacherSpeechTask = nil
        teacherIsSpeaking = false

        let listenLang = practicingTarget ? assetStore.outputLanguage : assetStore.inputLanguage
        teacherIsListening = true
        teacherLiveTranscript = ""
        teacherListeningLabel = practicingTarget
            ? "Repeat in \(assetStore.outputLanguage.displayName)..."
            : "Speak in \(assetStore.inputLanguage.displayName)..."
        teacherErrorMessage = nil

        teacherCaptureTask = Task {
            await previousSpeech?.value
            await manager.cancelTeacherPlayback()
            try? await Task.sleep(nanoseconds: 120_000_000)
            guard !Task.isCancelled else { return }

            do {
                let transcript = try await manager.captureSingleTeacherUtterance(inputLanguage: listenLang)
                self.teacherIsListening = false
                self.teacherListeningLabel = ""
                let normalized = IndicScriptNormalizer.normalize(
                    transcript,
                    inputLanguage: listenLang,
                    legacyMode: self.assetStore.scriptDisplayMode
                )
                let clean = normalized.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !clean.isEmpty else { return }

                if practicingTarget, let expectedSpeak = self.teacherCurrentLesson?.targetPhoneticSpeak {
                    let evaluation = TeacherPhoneticMatcher.score(spoken: clean, expectedPhonetic: expectedSpeak)
                    self.teacherLastEvaluation = evaluation
                    if evaluation.matchPercentage >= 50 {
                        self.teacherPracticeCount += 1
                    }
                } else {
                    self.teacherLastLearnerInput = clean
                    self.teacherLastEvaluation = nil
                    self.requestTeacherTranslation(learnerInput: clean)
                }
            } catch is CancellationError {
                self.teacherIsListening = false
                self.teacherListeningLabel = ""
            } catch {
                self.teacherIsListening = false
                self.teacherListeningLabel = ""
                self.teacherErrorMessage = error.localizedDescription
            }
        }
    }

    public func replayTeacherAudio(slow: Bool) {
        Haptics.tap()
        guard let lesson = teacherCurrentLesson,
              !lesson.targetPhoneticSpeak.isEmpty || !lesson.targetNativeScript.isEmpty else { return }
        let speed: Float = slow ? 0.78 : Float(assetStore.ttsSpeed)
        let targetLang = (assetStore.outputLanguage == .auto) ? PipelineLanguage.english : assetStore.outputLanguage
        let seg = TeacherSpeechSegment(
            nativeText: lesson.targetNativeScript,
            phoneticFallback: lesson.targetPhoneticSpeak,
            language: targetLang
        )
        playTeacherSegments([seg], speedOverride: speed)
    }

    public func cancelTeacherSpeech() {
        teacherSpeechTask?.cancel()
        teacherSpeechTask = nil
        teacherIsSpeaking = false
        Task {
            await manager?.cancelTeacherPlayback()
        }
    }

    public func closeTeacherSession() {
        teacherSpeechTask?.cancel()
        teacherSpeechTask = nil
        teacherIsSpeaking = false
        teacherCaptureTask?.cancel()
        teacherCaptureTask = nil
        teacherIsListening = false
        teacherListeningLabel = ""
        teacherLiveTranscript = ""
        Task {
            await manager?.cancelTeacherPlayback()
            await manager?.stopTeacherCapture()
            let input = assetStore.inputLanguage
            let output = assetStore.outputLanguage
            let mode = assetStore.interactionMode
            await manager?.updateLanguageSettings(input: input, output: output, mode: mode)
        }
    }

    private func loadInstantLessonAndSpeak(includeBilingualGuidance: Bool) {
        let nativeLang = (assetStore.inputLanguage == .auto) ? PipelineLanguage.punjabi : assetStore.inputLanguage
        let targetLang = (assetStore.outputLanguage == .auto) ? PipelineLanguage.english : assetStore.outputLanguage
        let lesson = VoicePipelineManager.instantTeacherLesson(
            topic: teacherTopic,
            nativeLanguage: nativeLang,
            targetLanguage: targetLang,
            challengeIndex: teacherChallengeIndex
        )
        teacherCurrentLesson = lesson
        teacherIsBusy = false
        teacherErrorMessage = nil

        var segments: [TeacherSpeechSegment] = []
        if includeBilingualGuidance {
            let guidance = VoicePipelineManager.teacherGuidance(
                topic: teacherTopic,
                nativeLanguage: nativeLang,
                targetLanguage: targetLang
            )
            segments.append(TeacherSpeechSegment(
                nativeText: guidance.speakEnglish,
                phoneticFallback: guidance.speakEnglish,
                language: .english
            ))
            if let knownSpeak = guidance.speakKnown, !knownSpeak.isEmpty {
                segments.append(TeacherSpeechSegment(
                    nativeText: guidance.displayKnown ?? knownSpeak,
                    phoneticFallback: knownSpeak,
                    language: nativeLang
                ))
            }
        }
        if !lesson.targetPhoneticSpeak.isEmpty || !lesson.targetNativeScript.isEmpty {
            segments.append(TeacherSpeechSegment(
                nativeText: lesson.targetNativeScript,
                phoneticFallback: lesson.targetPhoneticSpeak,
                language: targetLang
            ))
        }
        playTeacherSegments(segments, speedOverride: Float(assetStore.ttsSpeed))
    }

    private func requestTeacherTranslation(learnerInput: String) {
        cancelTeacherSpeech()
        guard let manager else { return }
        teacherIsBusy = true
        teacherErrorMessage = nil
        let topic = teacherTopic
        let nativeLang = (assetStore.inputLanguage == .auto) ? PipelineLanguage.punjabi : assetStore.inputLanguage
        let targetLang = (assetStore.outputLanguage == .auto) ? PipelineLanguage.english : assetStore.outputLanguage
        let idx = teacherChallengeIndex

        Task {
            let lesson = await manager.generateTeacherTurn(
                topic: topic,
                nativeLanguage: nativeLang,
                targetLanguage: targetLang,
                learnerInput: learnerInput,
                challengeIndex: idx
            )
            self.teacherCurrentLesson = lesson
            self.teacherIsBusy = false
            self.teacherPracticeCount += 1
            if !lesson.targetPhoneticSpeak.isEmpty || !lesson.targetNativeScript.isEmpty {
                let seg = TeacherSpeechSegment(
                    nativeText: lesson.targetNativeScript,
                    phoneticFallback: lesson.targetPhoneticSpeak,
                    language: targetLang
                )
                self.playTeacherSegments([seg], speedOverride: Float(assetStore.ttsSpeed))
            }
        }
    }

    private func playTeacherSegments(_ segments: [TeacherSpeechSegment], speedOverride: Float) {
        let prevTask = teacherSpeechTask
        teacherSpeechTask?.cancel()
        teacherSpeechTask = nil
        guard let manager, !segments.isEmpty else {
            teacherIsSpeaking = false
            return
        }
        teacherIsSpeaking = true
        teacherSpeechTask = Task {
            await prevTask?.value
            await manager.cancelTeacherPlayback()
            if !Task.isCancelled {
                await manager.speakTeacherSegments(segments, speedOverride: speedOverride)
            }
            if !Task.isCancelled {
                self.teacherIsSpeaking = false
            }
        }
    }

    // MARK: - Camera Vision Assistant Actions

    public func setCameraModeActive(_ active: Bool) {
        Haptics.tap()
        if active {
            if isActiveSessionPipeline {
                Task { await manager?.stopPipeline() }
            }
            isCameraModeActive = true
            cameraErrorMessage = nil
            if capturedCameraImage == nil {
                cameraController.startCamera()
            }
        } else {
            exitCameraMode()
        }
    }

    private var isActiveSessionPipeline: Bool {
        switch pipelineState {
        case .listening, .transcribing, .thinking, .speaking, .warmingModels:
            return true
        case .uninitialized, .pausedForMemoryPressure, .error:
            return false
        }
    }

    public func exitCameraMode() {
        cameraQuestionTask?.cancel()
        cameraQuestionTask = nil
        cameraAnalyzeTask?.cancel()
        cameraAnalyzeTask = nil
        cameraSpeechTask?.cancel()
        cameraSpeechTask = nil
        cameraIsListening = false
        cameraIsSpeaking = false
        cameraIsBusy = false
        cameraLiveTranscript = ""
        cameraController.stopCamera()
        isCameraModeActive = false
        Task {
            await manager?.cancelTeacherPlayback()
            await manager?.stopTeacherCapture()
            await manager?.updateLanguageSettings(
                input: assetStore.inputLanguage,
                output: assetStore.outputLanguage,
                mode: assetStore.interactionMode
            )
        }
    }

    public func captureCameraPhoto() {
        Haptics.impact()
        cameraErrorMessage = nil
        cameraAnswer = nil
        cameraQuestionText = ""
        Task {
            do {
                let image = try await cameraController.capturePhoto()
                self.capturedCameraImage = image
            } catch is CancellationError {
                // Ignore cancelled shutter
            } catch {
                self.cameraErrorMessage = error.localizedDescription
            }
        }
    }

    public func retakeCameraPhoto() {
        Haptics.tap()
        stopCameraAudio()
        cameraQuestionTask?.cancel()
        cameraQuestionTask = nil
        cameraAnalyzeTask?.cancel()
        cameraAnalyzeTask = nil
        cameraIsBusy = false
        cameraIsListening = false
        cameraLiveTranscript = ""
        capturedCameraImage = nil
        cameraAnswer = nil
        cameraQuestionText = ""
        cameraErrorMessage = nil
        cameraController.startCamera()
    }

    public func toggleCameraQuestionMic() {
        Haptics.tap()
        guard let manager, let photo = capturedCameraImage else { return }

        if cameraIsListening {
            Task {
                await manager.finishTeacherCapture()
            }
            return
        }

        stopCameraAudio()
        let firstLang = (assetStore.inputLanguage == .auto) ? PipelineLanguage.punjabi : assetStore.inputLanguage
        cameraIsListening = true
        cameraLiveTranscript = ""
        cameraErrorMessage = nil

        cameraQuestionTask = Task {
            await manager.cancelTeacherPlayback()
            try? await Task.sleep(nanoseconds: 120_000_000)
            guard !Task.isCancelled else { return }

            do {
                let transcript = try await manager.captureSingleTeacherUtterance(inputLanguage: firstLang)
                self.cameraIsListening = false
                self.cameraLiveTranscript = ""
                let clean = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !clean.isEmpty else { return }
                self.runCameraVisionQuery(image: photo, question: clean)
            } catch is CancellationError {
                self.cameraIsListening = false
                self.cameraLiveTranscript = ""
            } catch {
                self.cameraIsListening = false
                self.cameraLiveTranscript = ""
                self.cameraErrorMessage = error.localizedDescription
            }
        }
    }

    public func submitCameraQuestionText(_ rawText: String) {
        let clean = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, let photo = capturedCameraImage else { return }
        Haptics.tap()
        runCameraVisionQuery(image: photo, question: clean)
    }

    public func askCameraDefaultQuestion() {
        guard let photo = capturedCameraImage else { return }
        Haptics.tap()
        let firstLang = (assetStore.inputLanguage == .auto) ? PipelineLanguage.punjabi : assetStore.inputLanguage
        let defaultQ = Self.defaultCameraQuestion(for: firstLang)
        runCameraVisionQuery(image: photo, question: defaultQ)
    }

    public func replayCameraAnswerAudio() {
        Haptics.tap()
        guard let result = cameraAnswer, let manager else { return }
        stopCameraAudio()
        cameraIsSpeaking = true
        let speed = Float(assetStore.ttsSpeed)
        cameraSpeechTask = Task {
            await manager.speakCameraAnswer(result, speedOverride: speed)
            if !Task.isCancelled {
                self.cameraIsSpeaking = false
            }
        }
    }

    public func stopCameraAudio() {
        cameraSpeechTask?.cancel()
        cameraSpeechTask = nil
        cameraIsSpeaking = false
        Task {
            await manager?.cancelTeacherPlayback()
        }
    }

    private func runCameraVisionQuery(image: UIImage, question: String) {
        guard let manager else { return }
        stopCameraAudio()
        cameraAnalyzeTask?.cancel()
        cameraIsBusy = true
        cameraErrorMessage = nil
        cameraQuestionText = question
        let firstLang = (assetStore.inputLanguage == .auto) ? PipelineLanguage.punjabi : assetStore.inputLanguage

        cameraAnalyzeTask = Task {
            let result = await manager.analyzeCameraImage(
                image: image,
                question: question,
                firstLanguage: firstLang
            )
            guard !Task.isCancelled else { return }
            self.cameraAnswer = result
            self.cameraIsBusy = false
            self.replayCameraAnswerAudio()
        }
    }

    private static func defaultCameraQuestion(for lang: PipelineLanguage) -> String {
        switch lang {
        case .auto, .punjabi: return "ਕੈਮਰੇ ਦੇ ਸਾਹਮਣੇ ਕੀ ਹੈ? ਮੈਨੂੰ ਇਸ ਬਾਰੇ ਦੱਸੋ।"
        case .hindi: return "कैमरे के सामने क्या है? मुझे इसके बारे में बताइए।"
        case .english: return "What is in front of the camera? Tell me about it."
        case .bengali: return "ক্যামেরার সামনে কী আছে? আমাকে এর সম্পর্কে বলুন।"
        case .tamil: return "கேமராவின் முன் என்ன உள்ளது? அதைப் பற்றி சொல்லுங்கள்."
        case .telugu: return "కెమెరా ముందు ఏమి ఉంది? దాని గురించి చెప్పండి."
        case .marathi: return "कॅमेऱ्यासमोर काय आहे? मला याबद्दल सांगा."
        case .gujarati: return "કેમેરાની સામે શું છે? મને તેના વિશે કહો."
        case .kannada: return "ಕ್ಯಾಮೆರಾದ ಮುಂದೆ ಏನಿದೆ? ಅದರ ಬಗ್ಗೆ ಹೇಳಿ."
        }
    }

    private static func samplePhrase(for lang: PipelineLanguage) -> String {
        switch lang {
        case .auto, .punjabi: return "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ, ਅੱਜ ਮੌਸਮ ਕਿਵੇਂ ਹੈ?"
        case .hindi: return "नमस्ते, आज मौसम कैसा है?"
        case .english: return "Hello, how is the weather today?"
        case .bengali: return "নমস্কার, আজ আবহাওয়া কেমন?"
        case .tamil: return "வணக்கம், இன்று வானிலை எப்படி உள்ளது?"
        case .telugu: return "నమస్కారం, ఈ రోజు వాతావరణం ఎలా ఉంది?"
        case .marathi: return "नमस्कार, आज हवामान कसे आहे?"
        case .gujarati: return "નમસ્તે, આજે હવામાન કેવું છે?"
        case .kannada: return "ನಮಸ್ಕಾರ, ಇಂದು ಹವಾಮಾನ ಹೇಗಿದೆ?"
        }
    }

    private static func fallbackReply(for lang: PipelineLanguage, mode: AssistantInteractionMode) -> String {
        switch (lang, mode) {
        case (.english, .translate):
            return "Hello, how is the weather today?"
        case (.english, .smartAnswer):
            return "Hello! I am doing great. The weather looks lovely today."
        case (.punjabi, _), (.auto, _):
            return "NATIVE: ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ, ਅੱਜ ਮੌਸਮ ਕਿਵੇਂ ਹੈ?\nSPEAK: Sat sri akaal, ajj mausam kiven hai?"
        case (.hindi, _):
            return "NATIVE: नमस्ते, आज मौसम कैसा है?\nSPEAK: Namaste, aaj mausam kaisa hai?"
        case (.bengali, _):
            return "NATIVE: নমস্কার, আজ আবহাওয়া কেমন?\nSPEAK: Nomoshkar, aaj aabohaowa kemon?"
        case (.tamil, _):
            return "NATIVE: வணக்கம், இன்று வானிலை எப்படி உள்ளது?\nSPEAK: Vanakkam, indru vaanilai eppadi ulladhu?"
        case (.telugu, _):
            return "NATIVE: నమస్కారం, ఈ రోజు వాతావరణం ఎలా ఉంది?\nSPEAK: Namaskaram, ee roju vaataavaranam ela undi?"
        case (.marathi, _):
            return "NATIVE: नमस्कार, आज हवामान कसे आहे?\nSPEAK: Namaskar, aaj hawaamaan kase aahe?"
        case (.gujarati, _):
            return "NATIVE: નમસ્તે, આજે હવામાન કેવું છે?\nSPEAK: Namaste, aaje havaamaan kevu chhe?"
        case (.kannada, _):
            return "NATIVE: ನಮಸ್ಕಾರ, ಇಂದು ಹವಾಮಾನ ಹೇಗಿದೆ?\nSPEAK: Namaskara, indu havaamaana hegide?"
        }
    }

    private func bind(to manager: VoicePipelineManager) {
        manager.$state
            .receive(on: DispatchQueue.main)
            .sink { [weak self] newState in
                self?.pipelineState = newState
                if case .error(let msg) = newState {
                    self?.bannerErrorMessage = msg
                }
            }
            .store(in: &cancellables)

        manager.$availableMemoryMB
            .receive(on: DispatchQueue.main)
            .assign(to: &$availableMemoryMB)

        manager.$lastTranscript
            .receive(on: DispatchQueue.main)
            .assign(to: &$liveUserTranscript)

        manager.$streamingResponseText
            .receive(on: DispatchQueue.main)
            .assign(to: &$liveAssistantText)

        manager.$teacherLiveTranscript
            .receive(on: DispatchQueue.main)
            .sink { [weak self] partial in
                guard let self else { return }
                self.teacherLiveTranscript = partial
                if self.cameraIsListening {
                    self.cameraLiveTranscript = partial
                }
            }
            .store(in: &cancellables)

        manager.events
            .receive(on: DispatchQueue.main)
            .sink { [weak self] event in
                guard let self else { return }
                switch event {
                case .speechActivityChanged(let speaking):
                    self.isUserSpeaking = speaking
                case .turnCompleted(let metrics):
                    self.lastMetrics = metrics
                    let userText = self.liveUserTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
                    let aiText = self.liveAssistantText.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !userText.isEmpty || !aiText.isEmpty {
                        self.history.append(
                            ConversationTurn(
                                userNativeTranscript: userText,
                                assistantRomanisedText: aiText,
                                metrics: metrics
                            )
                        )
                    }
                    self.liveUserTranscript = ""
                    self.liveAssistantText = ""
                case .memoryPressureTriggered(let availMB):
                    self.availableMemoryMB = availMB
                default:
                    break
                }
            }
            .store(in: &cancellables)
    }
}

private enum Haptics {
    static func tap() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    static func impact() {
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }
}
