//
//  CameraVisionManager.swift
//  OfflineIndicVoiceAI
//
//  On-device rear camera preview, manual shutter capture, and offline Apple Vision
//  fallback/OCR helper for asking Gemma 4 about objects and text in front of the camera.
//

@preconcurrency import AVFoundation
import Foundation
import SwiftUI
import UIKit
import Vision
import os

/// Result produced by Apple's built-in on-device Vision classifiers & OCR as either
/// OCR context or a zero-extra-RAM fallback when the `.litertlm` file has no vision tower.
public struct OfflineVisualSummary: Sendable {
    public let labels: [String]
    public let recognizedText: String

    public var isEmpty: Bool {
        labels.isEmpty && recognizedText.isEmpty
    }
}

public enum OfflineVisualAnalyzer {
    public static func analyze(image: UIImage) async -> OfflineVisualSummary {
        guard let cgImage = image.cgImage else {
            return OfflineVisualSummary(labels: [], recognizedText: "")
        }

        return await Task.detached(priority: .userInitiated) {
            var detectedLabels: [String] = []
            var detectedTextLines: [String] = []

            let classifyRequest = VNClassifyImageRequest()
            let textRequest = VNRecognizeTextRequest()
            textRequest.recognitionLevel = .accurate
            textRequest.usesLanguageCorrection = true

            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            do {
                try handler.perform([classifyRequest, textRequest])
                if let results = classifyRequest.results {
                    detectedLabels = results
                        .filter { $0.confidence >= 0.18 }
                        .prefix(6)
                        .map { $0.identifier.replacingOccurrences(of: "_", with: " ") }
                }
                if let textObs = textRequest.results {
                    detectedTextLines = textObs
                        .compactMap { $0.topCandidates(1).first?.string }
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty }
                        .prefix(8)
                        .map { String($0) }
                }
            } catch {
                // Non-fatal: Gemma vision can still operate directly on image bytes if enabled.
            }

            return OfflineVisualSummary(
                labels: detectedLabels,
                recognizedText: detectedTextLines.joined(separator: " | ")
            )
        }.value
    }

    /// Produces an upright, memory-bounded PNG image (max 768px edge) suitable for LiteRT-LM `.imageData`.
    public static func prepareVisionPNGData(from image: UIImage, maxDimension: CGFloat = 768) -> Data? {
        let size = image.size
        guard size.width > 0, size.height > 0 else { return nil }
        let scale = min(1.0, maxDimension / max(size.width, size.height))
        let targetSize = CGSize(width: round(size.width * scale), height: round(size.height * scale))

        let rendererFormat = UIGraphicsImageRendererFormat.default()
        rendererFormat.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: targetSize, format: rendererFormat)
        let normalized = renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
        return normalized.pngData()
    }
}

/// Manages back-camera `AVCaptureSession` (video only; does not touch `AVAudioSession`)
/// so microphone voice questions and TTS playback remain conflict-free.
@MainActor
public final class CameraSessionController: NSObject, ObservableObject {
    @Published public private(set) var authorizationStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)
    @Published public private(set) var isSessionRunning: Bool = false
    @Published public var cameraError: String?

    public let captureSession = AVCaptureSession()

    private let logger = Logger(subsystem: "com.offlineindic.voice", category: "CameraSession")
    private let sessionQueue = DispatchQueue(label: "com.offlineindic.camera.session")
    private let photoOutput = AVCapturePhotoOutput()
    private var isConfigured = false
    private var photoContinuation: CheckedContinuation<UIImage, Error>?

    public func startCamera() {
        cameraError = nil
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        authorizationStatus = status

        switch status {
        case .authorized:
            configureAndStartSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.authorizationStatus = granted ? .authorized : .denied
                    if granted {
                        self.configureAndStartSession()
                    } else {
                        self.cameraError = "Camera permission is required to capture photos. Enable it in iOS Settings."
                    }
                }
            }
        case .denied, .restricted:
            cameraError = "Camera access is disabled. Please enable Camera permission for Vaani Local in iOS Settings."
        @unknown default:
            cameraError = "Camera access unavailable."
        }
    }

    public func stopCamera() {
        let session = captureSession
        sessionQueue.async {
            if session.isRunning {
                session.stopRunning()
            }
            Task { @MainActor [weak self] in
                self?.isSessionRunning = false
            }
        }
    }

    public func capturePhoto() async throws -> UIImage {
        guard authorizationStatus == .authorized else {
            throw NSError(domain: "CameraSession", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Camera permission not granted."
            ])
        }

        if let existing = photoContinuation {
            photoContinuation = nil
            existing.resume(throwing: CancellationError())
        }

        return try await withCheckedThrowingContinuation { continuation in
            self.photoContinuation = continuation
            let settings = AVCapturePhotoSettings()
            sessionQueue.async { [weak self] in
                guard let self else { return }
                guard self.captureSession.isRunning else {
                    Task { @MainActor [weak self] in
                        let cont = self?.photoContinuation
                        self?.photoContinuation = nil
                        cont?.resume(throwing: NSError(
                            domain: "CameraSession",
                            code: -2,
                            userInfo: [NSLocalizedDescriptionKey: "Camera preview is not active. Tap Retake to restart camera."]
                        ))
                    }
                    return
                }
                self.photoOutput.capturePhoto(with: settings, delegate: self)
            }
        }
    }

    private func configureAndStartSession() {
        let session = captureSession
        let output = photoOutput
        let alreadyConfigured = isConfigured

        sessionQueue.async { [weak self] in
            guard let self else { return }
            if !alreadyConfigured {
                session.beginConfiguration()
                session.sessionPreset = .photo
                session.automaticallyConfiguresApplicationAudioSession = false

                guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                      let input = try? AVCaptureDeviceInput(device: camera),
                      session.canAddInput(input) else {
                    session.commitConfiguration()
                    Task { @MainActor [weak self] in
                        self?.cameraError = "Back camera is not available on this device."
                    }
                    return
                }
                session.addInput(input)

                if session.canAddOutput(output) {
                    session.addOutput(output)
                }
                session.commitConfiguration()
                Task { @MainActor [weak self] in
                    self?.isConfigured = true
                }
            }

            if !session.isRunning {
                session.startRunning()
            }
            Task { @MainActor [weak self] in
                self?.isSessionRunning = true
            }
        }
    }
}

extension CameraSessionController: AVCapturePhotoCaptureDelegate {
    nonisolated public func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        if let error {
            Task { @MainActor [weak self] in
                let cont = self?.photoContinuation
                self?.photoContinuation = nil
                cont?.resume(throwing: error)
            }
            return
        }

        guard let data = photo.fileDataRepresentation(),
              let rawImage = UIImage(data: data) else {
            Task { @MainActor [weak self] in
                let cont = self?.photoContinuation
                self?.photoContinuation = nil
                cont?.resume(throwing: NSError(
                    domain: "CameraSession",
                    code: -3,
                    userInfo: [NSLocalizedDescriptionKey: "Failed to read captured photo bytes."]
                ))
            }
            return
        }

        // Normalize orientation & downsample off the main thread for fast Vision/LLM handoff.
        let rendererFormat = UIGraphicsImageRendererFormat.default()
        rendererFormat.scale = 1.0
        let maxEdge: CGFloat = 1024
        let scale = min(1.0, maxEdge / max(rawImage.size.width, rawImage.size.height))
        let targetSize = CGSize(width: round(rawImage.size.width * scale), height: round(rawImage.size.height * scale))
        let uprightImage = UIGraphicsImageRenderer(size: targetSize, format: rendererFormat).image { _ in
            rawImage.draw(in: CGRect(origin: .zero, size: targetSize))
        }

        Task { @MainActor [weak self] in
            self?.stopCamera()
            let cont = self?.photoContinuation
            self?.photoContinuation = nil
            cont?.resume(returning: uprightImage)
        }
    }
}

/// Live `AVCaptureVideoPreviewLayer` container embedded directly inside the main-screen Camera box.
public struct CameraPreviewView: UIViewRepresentable {
    public let session: AVCaptureSession

    public init(session: AVCaptureSession) {
        self.session = session
    }

    public func makeUIView(context: Context) -> PreviewContainerView {
        let view = PreviewContainerView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    public func updateUIView(_ uiView: PreviewContainerView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
    }

    public final class PreviewContainerView: UIView {
        override public class var layerClass: AnyClass {
            AVCaptureVideoPreviewLayer.self
        }

        public var previewLayer: AVCaptureVideoPreviewLayer {
            // Safe cast guaranteed by `layerClass` override above.
            layer as! AVCaptureVideoPreviewLayer
        }

        public override func layoutSubviews() {
            super.layoutSubviews()
            previewLayer.frame = bounds
            if let connection = previewLayer.connection, connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }
        }
    }
}
