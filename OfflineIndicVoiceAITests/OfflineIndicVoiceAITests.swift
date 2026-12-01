import XCTest
@testable import VaaniLocal

final class OfflineIndicVoiceAITests: XCTestCase {

    // MARK: - 1. Indic Script Normalization & Phonetic Bridge

    func testIndicScriptNormalizationEnforcesPureScripts() {
        // Devanagari -> Gurmukhi (avoid broken Conjuncts like ਤ੍ਰ & Hindi endings)
        let mixedPunjabi = "मैं हेमकुंड साहिब की यात्रा करना पसंद करूँगा"
        let normalizedPunjabi = IndicScriptNormalizer.normalize(mixedPunjabi, inputLanguage: .punjabi)
        XCTAssertTrue(normalizedPunjabi.contains("ਯਾਤਰਾ"))
        XCTAssertFalse(normalizedPunjabi.contains("ਤ੍ਰ"))
        XCTAssertFalse(normalizedPunjabi.contains("੍ "))
        XCTAssertFalse(normalizedPunjabi.unicodeScalars.contains { (0x0900...0x097F).contains($0.value) },
                       "Leaked Devanagari character in normalized Punjabi: \(normalizedPunjabi)")

        // Gurmukhi -> Devanagari for Hindi
        let punjabiCharsInHindi = "नमस्ते ਤੁਸੀਂ कैसे हैं?"
        let normalizedHindi = IndicScriptNormalizer.normalize(punjabiCharsInHindi, inputLanguage: .hindi)
        XCTAssertFalse(normalizedHindi.unicodeScalars.contains { (0x0A00...0x0A7F).contains($0.value) })

        // Telugu / Tamil / Bengali / Gujarati / Kannada strip foreign Indic blocks
        let contaminatedTelugu = "నమస్కారం नमस्ते"
        let cleanTelugu = IndicScriptNormalizer.normalize(contaminatedTelugu, inputLanguage: .telugu)
        XCTAssertTrue(cleanTelugu.contains("నమస్కారం"))
        XCTAssertFalse(cleanTelugu.unicodeScalars.contains { (0x0900...0x097F).contains($0.value) })

        // English rescue turns accidental Indic script into phonetic Latin
        let rescuedEnglish = IndicScriptNormalizer.normalize("नमस्ते", inputLanguage: .english)
        XCTAssertFalse(rescuedEnglish.unicodeScalars.contains { (0x0900...0x0D7F).contains($0.value) })
    }

    func testToPhoneticLatinSupportsAllIndicScripts() {
        let samples: [(PipelineLanguage, String)] = [
            (.punjabi, "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ"),
            (.hindi, "नमस्ते"),
            (.telugu, "నమస్కారం"),
            (.tamil, "வணக்கம்"),
            (.bengali, "নমস্কার"),
            (.gujarati, "નમસ્તે"),
            (.kannada, "ನಮಸ್ಕಾರ")
        ]
        for (lang, script) in samples {
            let phonetic = IndicScriptNormalizer.toPhoneticLatin(script)
            XCTAssertFalse(phonetic.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                           "Phonetic conversion returned empty for \(lang.displayName)")
            XCTAssertFalse(phonetic.unicodeScalars.contains { (0x0900...0x0D7F).contains($0.value) },
                           "Residual Indic scalar in phonetic output for \(lang.displayName): \(phonetic)")
        }
    }

    // MARK: - 2. Kokoro Phonemizer & Stream Chunker

    func testKokoroPhonemizerHandlesEnglishAndIndicWithRealisticVocab() throws {
        // Write a realistic subset matching Kokoro-82M vocab.json keys (g is absent, ɡ is present!)
        let vocab: [String: Int64] = [
            " ": 16, ".": 4, "!": 5, "?": 6, ",": 3,
            "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50,
            "i": 51, "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57,
            "p": 58, "q": 59, "r": 60, "s": 61, "t": 62, "u": 63, "v": 64,
            "w": 65, "x": 66, "y": 67, "z": 68,
            "ɡ": 70, "ɹ": 71, "ʃ": 72, "ʒ": 73, "θ": 74, "ð": 75, "ŋ": 76,
            "ɑ": 77, "æ": 78, "ɔ": 79, "ə": 80, "ɛ": 81, "ɜ": 82, "ɪ": 83,
            "ʊ": 84, "ʌ": 85, "ˈ": 86, "ː": 87
        ]
        let tempURL = FileManager.default.temporaryDirectory.appendingPathComponent("test_kokoro_vocab.json")
        try JSONEncoder().encode(vocab).write(to: tempURL)
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let phonemizer = try IndicRomanKokoroPhonemizer(vocabJSONPath: tempURL.path)
        let utterances = [
            "Welcome to Greetings! Say something in Punjabi using Mic or Keyboard, or practice this Telugu starter.",
            "Jee aayaan nu! Mic jaan keyboard naal Punjabi vich kujh kaho.",
            "Namaskaram, meeru ela unnaaru?",
            "Vanakkam, neengal eppadi irukkireergal?",
            "Sat sri akaal, tusi kiven ho?"
        ]
        for text in utterances {
            let ids = try phonemizer.phonemizeAndTokenize(text, maxTokens: 510)
            XCTAssertFalse(ids.isEmpty, "Empty tokens for: \(text)")
            XCTAssertLessThanOrEqual(ids.count, 510)
            // Verify IPA 'ɡ' token (id 70) is actually produced when 'g' appears (never silently dropped)
            if text.lowercased().contains("greetings") || text.lowercased().contains("telugu") {
                XCTAssertTrue(ids.contains(70), "Expected IPA ɡ token (70) in: \(text)")
            }
        }
    }

    func testTransliterationStreamChunkerStripsIndicAndMarkdown() {
        var chunker = TransliterationStreamChunker()
        let first = chunker.append(token: "**Namaskaram**! ਨਮਸਤੇ Meeru ela unnaaru?")
        let tail = chunker.flush()
        let combined = (first + (tail.map { [$0] } ?? [])).joined(separator: " ")
        XCTAssertTrue(combined.contains("Namaskaram"))
        XCTAssertFalse(combined.contains("*"))
        XCTAssertFalse(combined.unicodeScalars.contains { (0x0900...0x0D7F).contains($0.value) })
    }

    // MARK: - 3. Teacher Mode Curriculum, Guidance & Phonetic Scorer

    @MainActor
    func testInstantTeacherCurriculumCoversAllTopicsAndLanguagePairs() {
        let outputLangs = PipelineLanguage.outputCases
        for topic in TeacherTopic.allCases {
            for known in outputLangs {
                for target in outputLangs {
                    let lesson = VoicePipelineManager.instantTeacherLesson(
                        topic: topic,
                        nativeLanguage: known,
                        targetLanguage: target,
                        challengeIndex: 0
                    )
                    XCTAssertFalse(lesson.teacherPromptText.isEmpty)
                    XCTAssertFalse(lesson.sourceNativeScript.isEmpty)
                    XCTAssertFalse(lesson.targetNativeScript.isEmpty)
                    XCTAssertFalse(lesson.targetPhoneticSpeak.isEmpty)
                    if known == .english {
                        XCTAssertNil(lesson.teacherGuidanceSecondary)
                    } else {
                        XCTAssertNotNil(lesson.teacherGuidanceSecondary)
                    }
                }
            }
        }
    }

    func testTeacherPhoneticMatcherAcrossScripts() {
        let exactTelugu = TeacherPhoneticMatcher.score(
            spoken: "నమస్కారం మీరు ఎలా ఉన్నారు",
            expectedPhonetic: "Namaskaram, meeru ela unnaaru?"
        )
        XCTAssertGreaterThanOrEqual(exactTelugu.matchPercentage, 70)

        let emptyAttempt = TeacherPhoneticMatcher.score(spoken: "   ", expectedPhonetic: "Hello")
        XCTAssertEqual(emptyAttempt.matchPercentage, 0)
    }

    // MARK: - 4. System Prompts & Language Purity Rules

    func testPromptBuildersEnforceTargetAndCameraFirstLanguage() {
        for lang in PipelineLanguage.outputCases {
            let translatePrompt = GemmaSystemPrompt.build(input: .punjabi, output: lang, mode: .translate)
            XCTAssertTrue(translatePrompt.contains(lang.displayName))

            let camPrompt = GemmaSystemPrompt.buildCameraPrompt(firstLanguage: lang)
            XCTAssertTrue(camPrompt.contains(lang.displayName) || lang == .english)
        }
    }

    // MARK: - 5. Camera Vision Pipeline & Fallback Verification

    func testOfflineVisualAnalyzerAndFirstLanguageCameraAnswer() async throws {
        // Synthesize a high-contrast image containing printed text for Vision OCR + PNG resizing test
        let size = CGSize(width: 900, height: 600)
        let renderer = UIGraphicsImageRenderer(size: size)
        let testImage = renderer.image { ctx in
            UIColor.white.setFill()
            ctx.fill(CGRect(origin: .zero, size: size))
            let attrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 72),
                .foregroundColor: UIColor.black
            ]
            NSString(string: "COFFEE CUP").draw(at: CGPoint(x: 120, y: 240), withAttributes: attrs)
        }

        let png = OfflineVisualAnalyzer.prepareVisionPNGData(from: testImage, maxDimension: 768)
        XCTAssertNotNil(png)
        if let png, let resized = UIImage(data: png) {
            XCTAssertLessThanOrEqual(max(resized.size.width, resized.size.height), 768.5)
        }

        let summary = await OfflineVisualAnalyzer.analyze(image: testImage)
        // Vision OCR should recognize COFFEE CUP in rendered bitmap on iOS Simulator
        XCTAssertTrue(summary.recognizedText.uppercased().contains("COFFEE") || !summary.isEmpty)

        // End-to-end structural manager camera query should answer strictly in the selected first language
        let store = await MainActor.run { ModelAssetStore() }
        let config = await MainActor.run { store.buildPipelineConfiguration() }
        let manager = try await VoicePipelineManager(configuration: config)

        let punjabiAnswer = await manager.analyzeCameraImage(image: testImage, question: "", firstLanguage: .punjabi)
        XCTAssertEqual(punjabiAnswer.language, .punjabi)
        XCTAssertFalse(punjabiAnswer.writtenAnswerInFirstLanguage.isEmpty)
        XCTAssertFalse(punjabiAnswer.writtenAnswerInFirstLanguage.unicodeScalars.contains {
            (0x0900...0x097F).contains($0.value) || (0x0C00...0x0CFF).contains($0.value)
        })

        let hindiAnswer = await manager.analyzeCameraImage(image: testImage, question: "यह क्या है?", firstLanguage: .hindi)
        XCTAssertEqual(hindiAnswer.language, .hindi)
        XCTAssertFalse(hindiAnswer.writtenAnswerInFirstLanguage.isEmpty)
        XCTAssertFalse(hindiAnswer.writtenAnswerInFirstLanguage.unicodeScalars.contains {
            (0x0A00...0x0A7F).contains($0.value)
        })
    }

    // MARK: - 6. Full PipelineViewModel Integration Across Modes

    @MainActor
    func testPipelineViewModelModesAndStateTransitions() async {
        let store = ModelAssetStore()
        store.inputLanguageRaw = PipelineLanguage.punjabi.rawValue
        store.outputLanguageRaw = PipelineLanguage.telugu.rawValue
        let vm = PipelineViewModel(assetStore: store)

        // Language swap
        vm.swapLanguages()
        XCTAssertEqual(store.inputLanguage, .telugu)
        XCTAssertEqual(store.outputLanguage, .punjabi)
        vm.swapLanguages()
        XCTAssertEqual(store.inputLanguage, .punjabi)
        XCTAssertEqual(store.outputLanguage, .telugu)

        // Teacher session lifecycle
        vm.openTeacherSession()
        XCTAssertNotNil(vm.teacherCurrentLesson)
        XCTAssertFalse(vm.teacherIsBusy)

        vm.selectTeacherTopic(.travel)
        XCTAssertEqual(vm.teacherTopic, .travel)
        XCTAssertNotNil(vm.teacherCurrentLesson?.sourceNativeScript)
        XCTAssertNotNil(vm.teacherCurrentLesson?.targetNativeScript)

        vm.nextTeacherChallenge()
        XCTAssertNotNil(vm.teacherCurrentLesson)
        vm.closeTeacherSession()
        XCTAssertFalse(vm.teacherIsListening)

        // Camera state transitions
        vm.setCameraModeActive(true)
        XCTAssertTrue(vm.isCameraModeActive)
        vm.retakeCameraPhoto()
        XCTAssertNil(vm.capturedCameraImage)
        vm.exitCameraMode()
        XCTAssertFalse(vm.isCameraModeActive)

        // Turn list deletion / clear
        vm.clearConversation()
        XCTAssertTrue(vm.history.isEmpty)
    }
}
