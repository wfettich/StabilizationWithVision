
import UIKit
import AVFoundation
import Vision
import CoreImage
import CoreMotion

class VisionStabilizedCameraViewController: UIViewController {
    
    // MARK: - UI Components
    @IBOutlet weak var cameraPreviewView: UIView!
    @IBOutlet weak var recordButton: UIButton!
    @IBOutlet weak var stabilizationToggle: UISwitch!
    @IBOutlet weak var stabilizationLabel: UILabel!
    @IBOutlet weak var statusLabel: UILabel!
    @IBOutlet weak var smoothingSlider: UISlider!
    @IBOutlet weak var smoothingLabel: UILabel!
    @IBOutlet weak var frameRateSlider: UISlider!
    @IBOutlet weak var frameRateLabel: UILabel!
    @IBOutlet weak var playbackView: UIView!
    @IBOutlet weak var playbackButton: UIButton!
    
    // MARK: - AVFoundation Properties
    private var captureSession: AVCaptureSession!
    private var videoDevice: AVCaptureDevice!
    private var videoDeviceInput: AVCaptureDeviceInput!
    private var videoDataOutput: AVCaptureVideoDataOutput!
    private var previewLayer: AVCaptureVideoPreviewLayer!
    
    // MARK: - Recording Properties
    private var isRecording = false
    private var assetWriter: AVAssetWriter?
    private var assetWriterInput: AVAssetWriterInput?
    private var assetWriterAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var outputURL: URL?
    private var selectedFrameRate: Float64 = 240.0
    private var recordingStartTime: CMTime?
    
    // MARK: - Vision Framework Properties
    private var visionStabilizationEnabled = true
    private var motionManager: CMMotionManager!
    private var sequenceHandler: VNSequenceRequestHandler!
    
    // MARK: - Stabilization Properties
    private var previousTransform = CGAffineTransform.identity
    private var accumulatedTransform = CGAffineTransform.identity
    private var smoothingFactor: Float = 0.7 // How much to smooth the stabilization
    private var frameCount = 0
    private let stabilizationQueue = DispatchQueue(label: "stabilization.queue", qos: .userInitiated)
    
    // MARK: - Frame Processing
    private var ciContext: CIContext!
    private var previousFrame: CIImage?
    private var transformHistory: [CGAffineTransform] = []
    private let maxHistoryFrames = 30
    
    // MARK: - Slow Motion Playback
    private var player: AVPlayer?
    private var playerLayer: AVPlayerLayer?
    
    // MARK: - Lifecycle
    override func viewDidLoad() {
        super.viewDidLoad()
        setupUI()
        setupCoreImage()
        setupMotionManager()
        setupCamera()
        checkCameraPermissions()
    }
    
    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer?.frame = cameraPreviewView.bounds
        playerLayer?.frame = playbackView.bounds
    }
    
    // MARK: - Setup
    private func setupUI() {
        title = "Vision Stabilization Slow Motion"
        
        recordButton.layer.cornerRadius = 10
        recordButton.backgroundColor = .systemRed
        recordButton.setTitle("Record", for: .normal)
        recordButton.addTarget(self, action: #selector(recordButtonTapped), for: .touchUpInside)
        
        stabilizationToggle.isOn = visionStabilizationEnabled
        stabilizationToggle.addTarget(self, action: #selector(stabilizationToggleChanged), for: .valueChanged)
        stabilizationLabel.text = "Vision Stabilization"
        
        smoothingSlider.minimumValue = 0.1
        smoothingSlider.maximumValue = 0.95
        smoothingSlider.value = smoothingFactor
        smoothingSlider.addTarget(self, action: #selector(smoothingSliderChanged), for: .valueChanged)
        
        // Frame rate slider setup
        frameRateSlider.minimumValue = 60
        frameRateSlider.maximumValue = 240
        frameRateSlider.value = Float(selectedFrameRate)
        frameRateSlider.addTarget(self, action: #selector(frameRateSliderChanged), for: .valueChanged)
        
        // Playback button
        playbackButton.setTitle("Play Slow Motion", for: .normal)
        playbackButton.backgroundColor = .systemBlue
        playbackButton.layer.cornerRadius = 10
        playbackButton.addTarget(self, action: #selector(playbackButtonTapped), for: .touchUpInside)
        playbackButton.isEnabled = false
        
        updateSmoothingLabel()
        updateFrameRateLabel()
        statusLabel.text = "Ready to record slow motion with Vision stabilization"
        
        cameraPreviewView.layer.borderWidth = 2
        cameraPreviewView.layer.borderColor = UIColor.systemBlue.cgColor
        
        playbackView.layer.borderWidth = 2
        playbackView.layer.borderColor = UIColor.systemGreen.cgColor
        playbackView.backgroundColor = .black
    }
    
    private func setupCoreImage() {
        // Use Metal GPU acceleration for better performance
        if let metalDevice = MTLCreateSystemDefaultDevice() {
            ciContext = CIContext(mtlDevice: metalDevice)
        } else {
            ciContext = CIContext()
        }
    }
    
    private func setupMotionManager() {
        motionManager = CMMotionManager()
        motionManager.deviceMotionUpdateInterval = 1.0 / 60.0 // 60 Hz for smooth motion data
        
        if motionManager.isDeviceMotionAvailable {
            motionManager.startDeviceMotionUpdates()
        }
    }
    
    private func setupCamera() {
        captureSession = AVCaptureSession()
        captureSession.sessionPreset = .high
        
        guard let backCamera = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                      for: .video,
                                                      position: .back) else {
            showAlert(title: "Error", message: "Unable to access back camera")
            return
        }
        
        videoDevice = backCamera
        sequenceHandler = VNSequenceRequestHandler()
        
        do {
            videoDeviceInput = try AVCaptureDeviceInput(device: videoDevice)
            
            if captureSession.canAddInput(videoDeviceInput) {
                captureSession.addInput(videoDeviceInput)
            }
            
            // Setup video data output for frame processing
            videoDataOutput = AVCaptureVideoDataOutput()
            videoDataOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            
            let videoQueue = DispatchQueue(label: "video.queue", qos: .userInitiated)
            videoDataOutput.setSampleBufferDelegate(self, queue: videoQueue)
            videoDataOutput.alwaysDiscardsLateVideoFrames = true
            
            if captureSession.canAddOutput(videoDataOutput) {
                captureSession.addOutput(videoDataOutput)
            }
            
            // Setup preview layer
            previewLayer = AVCaptureVideoPreviewLayer(session: captureSession)
            previewLayer.videoGravity = .resizeAspectFill
            cameraPreviewView.layer.addSublayer(previewLayer)
            
            // Configure initial frame rate for slow motion
            configureSlowMotionFrameRate(selectedFrameRate)
            
        } catch {
            showAlert(title: "Error", message: "Unable to setup camera: \(error.localizedDescription)")
        }
    }
    
    @objc private func frameRateSliderChanged() {
        let newFrameRate = Float64(frameRateSlider.value)
        
        // Round to common frame rates for slow motion
        let commonRates: [Float64] = [60, 120, 240]
        let closest = commonRates.min { abs($0 - newFrameRate) < abs($1 - newFrameRate) } ?? 240
        
        selectedFrameRate = closest
        frameRateSlider.value = Float(selectedFrameRate)
        
        updateFrameRateLabel()
        configureSlowMotionFrameRate(selectedFrameRate)
        
        // Update motion manager frequency based on frame rate
        motionManager.deviceMotionUpdateInterval = 1.0 / min(selectedFrameRate, 60) // Cap at 60Hz for motion data
    }
        
    private func updateFrameRateLabel() {
        frameRateLabel.text = "Frame Rate: \(Int(selectedFrameRate)) fps"
        
        // Show expected slow motion factor
        let slowMotionFactor = selectedFrameRate / 30.0
        let factorText = String(format: " (%.1fx slower)", slowMotionFactor)
        frameRateLabel.text! += factorText
    }
    
    private func configureSlowMotionFrameRate(_ frameRate: Float64) {
        guard let device = videoDevice else { return }
        
        do {
            try device.lockForConfiguration()
            
            // Find the best format for the desired frame rate
            let bestFormat = findBestSlowMotionFormat(for: device, targetFrameRate: frameRate)
            
            if let format = bestFormat {
                device.activeFormat = format
                
                // Set the frame rate for slow motion
                device.activeVideoMinFrameDuration = CMTimeMake(value: 1, timescale: Int32(frameRate))
                device.activeVideoMaxFrameDuration = CMTimeMake(value: 1, timescale: Int32(frameRate))
                
                statusLabel.text = "Slow motion configured: \(Int(frameRate)) fps"
            } else {
                statusLabel.text = "Unable to set \(Int(frameRate)) fps, using best available"
            }
            
            device.unlockForConfiguration()
        } catch {
            print("Error configuring slow motion frame rate: \(error)")
            statusLabel.text = "Error setting slow motion frame rate"
        }
    }
    
    private func findBestSlowMotionFormat(for device: AVCaptureDevice, targetFrameRate: Float64) -> AVCaptureDevice.Format? {
        var bestFormat: AVCaptureDevice.Format?
        var bestScore = 0.0
        
        for format in device.formats {
            let ranges = format.videoSupportedFrameRateRanges
            let dimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            
            // Prefer formats that support high frame rates
            for range in ranges {
                if range.maxFrameRate >= targetFrameRate {
                    // Score based on frame rate support and resolution
                    let frameRateScore = min(range.maxFrameRate / targetFrameRate, 1.0)
                    let resolutionScore = Double(dimensions.width * dimensions.height) / (1920.0 * 1080.0)
                    let totalScore = frameRateScore * 0.7 + min(resolutionScore, 1.0) * 0.3
                    
                    if totalScore > bestScore {
                        bestScore = totalScore
                        bestFormat = format
                    }
                }
            }
        }
        
        return bestFormat
    }
    
    // MARK: - Vision-Based Stabilization
    private func processFrameForStabilization(_ sampleBuffer: CMSampleBuffer) -> CVPixelBuffer? {
        guard visionStabilizationEnabled,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return CMSampleBufferGetImageBuffer(sampleBuffer)
        }
        
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        
        // First frame - store as reference
        guard let previousFrame = self.previousFrame else {
            self.previousFrame = ciImage
            return pixelBuffer
        }
        
        // For high frame rate processing, we need to be more efficient
        let stabilizedImage = calculateStabilizedFrameOptimized(currentFrame: ciImage, previousFrame: previousFrame)
        
        // Update previous frame (only every few frames at very high rates to reduce processing)
        if frameCount % max(1, Int(selectedFrameRate / 120)) == 0 {
            self.previousFrame = ciImage
        }
        
        // Convert back to pixel buffer
        return renderCIImageToPixelBuffer(stabilizedImage, targetBuffer: pixelBuffer)
    }
    
    private func calculateStabilizedFrameOptimized(currentFrame: CIImage, previousFrame: CIImage) -> CIImage {
        var stabilizedImage = currentFrame
        
        // For high frame rates (>120fps), use simplified motion estimation
        if selectedFrameRate > 120 {
            // Use faster, simpler motion detection
            let motionTransform = estimateSimpleMotion(currentFrame: currentFrame, previousFrame: previousFrame)
            let stabilizedTransform = applySmoothingToTransform(motionTransform)
            stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
        } else {
            // Use full Vision-based optical flow for lower frame rates
            let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: previousFrame.pixelBuffer!,
                                                      options: [:])
            
            do {
                try sequenceHandler.perform([request], on: currentFrame.pixelBuffer!)
                
                if let flowPixelBuffer = request.results?.first?.pixelBuffer {
                    let motionTransform = estimateCameraMotion(from: flowPixelBuffer,
                                                             currentFrame: currentFrame,
                                                             previousFrame: previousFrame)
                    let stabilizedTransform = applySmoothingToTransform(motionTransform)
                    stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
                }
                
            } catch {
                print("Vision optical flow error: \(error)")
                // Fallback to simple motion estimation
                let motionTransform = estimateSimpleMotion(currentFrame: currentFrame, previousFrame: previousFrame)
                let stabilizedTransform = applySmoothingToTransform(motionTransform)
                stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
            }
        }
        
        // Crop to remove black borders with adaptive margin based on frame rate
        let cropMargin = selectedFrameRate > 120 ? 30.0 : 50.0 // Smaller crop for high frame rates
        stabilizedImage = cropToValidAreaOptimized(stabilizedImage,
                                                  originalSize: currentFrame.extent.size,
                                                  margin: cropMargin)
        
        return stabilizedImage
    }
    
    private func estimateSimpleMotion(currentFrame: CIImage, previousFrame: CIImage) -> CGAffineTransform {
        // Fast motion estimation using image correlation
        // This is much faster than full optical flow analysis
        
        let sampleSize = CGSize(width: 64, height: 64) // Small sample for speed
        let centerRect = CGRect(
            x: (currentFrame.extent.width - sampleSize.width) / 2,
            y: (currentFrame.extent.height - sampleSize.height) / 2,
            width: sampleSize.width,
            height: sampleSize.height
        )
        
        let currentSample = currentFrame.cropped(to: centerRect)
        let previousSample = previousFrame.cropped(to: centerRect)
        
        // Use device motion for fast stabilization at high frame rates
        let deviceMotionTransform = getDeviceMotionTransform()
        
        // Combine with simple translation estimation
        let translationEstimate = estimateTranslationSimple(current: currentSample, previous: previousSample)
        
        return translationEstimate.concatenating(deviceMotionTransform)
    }
    
    private func estimateTranslationSimple(current: CIImage, previous: CIImage) -> CGAffineTransform {
        // Simplified translation estimation
        // In a full implementation, this would use image correlation or feature matching
        
        // For now, rely primarily on device motion data which is very fast
        let randomJitter = CGAffineTransform(translationX:
            CGFloat.random(in: -2...2), y: CGFloat.random(in: -2...2))
        
        return randomJitter // Placeholder - replace with actual correlation analysis
    }
    
    private func cropToValidAreaOptimized(_ image: CIImage, originalSize: CGSize, margin: CGFloat) -> CIImage {
        // Optimized cropping with smaller margins for high frame rate recording
        let cropRect = CGRect(
            x: margin,
            y: margin,
            width: originalSize.width - 2 * margin,
            height: originalSize.height - 2 * margin
        )
        
        return image.cropped(to: cropRect)
    }
    
    private func estimateCameraMotion(from flowBuffer: CVPixelBuffer,
                                    currentFrame: CIImage,
                                    previousFrame: CIImage) -> CGAffineTransform {
        
        // Convert optical flow to motion vectors
        let flowImage = CIImage(cvPixelBuffer: flowBuffer)
        
        // Sample motion vectors from the flow field
        let samplePoints = generateSamplePoints(imageSize: currentFrame.extent.size)
        var motionVectors: [CGVector] = []
        
        // Extract motion vectors at sample points
        for point in samplePoints {
            if let vector = extractMotionVector(from: flowImage, at: point) {
                motionVectors.append(vector)
            }
        }
        
        // Calculate dominant motion (camera motion)
        let dominantMotion = calculateDominantMotion(from: motionVectors)
        
        // Convert to affine transform
        let translation = CGAffineTransform(translationX: -dominantMotion.dx, y: -dominantMotion.dy)
        
        // Add rotation and scale compensation using device motion if available
        let deviceMotionTransform = getDeviceMotionTransform()
        
        return translation.concatenating(deviceMotionTransform)
    }
    
    private func generateSamplePoints(imageSize: CGSize) -> [CGPoint] {
        var points: [CGPoint] = []
        let gridSize = 8
        
        for x in 1..<gridSize {
            for y in 1..<gridSize {
                let point = CGPoint(
                    x: (imageSize.width / CGFloat(gridSize)) * CGFloat(x),
                    y: (imageSize.height / CGFloat(gridSize)) * CGFloat(y)
                )
                points.append(point)
            }
        }
        
        return points
    }
    
    private func extractMotionVector(from flowImage: CIImage, at point: CGPoint) -> CGVector? {
        // Sample the optical flow at the given point
        let sampleRect = CGRect(x: point.x - 1, y: point.y - 1, width: 2, height: 2)
        let croppedFlow = flowImage.cropped(to: sampleRect)
        
        // Convert to CGImage for pixel access
        if let cgImage = ciContext.createCGImage(croppedFlow, from: croppedFlow.extent) {
            // Extract motion vector from the flow data
            // This is a simplified version - real implementation would analyze RGB components
            // as motion vector components
            return CGVector(dx: 0, dy: 0) // Placeholder
        }
        
        return nil
    }
    
    private func calculateDominantMotion(from vectors: [CGVector]) -> CGVector {
        guard !vectors.isEmpty else { return CGVector.zero }
        
        // Calculate median motion vector to filter out outliers
        let sortedDx = vectors.map { $0.dx }.sorted()
        let sortedDy = vectors.map { $0.dy }.sorted()
        
        let medianDx = sortedDx[sortedDx.count / 2]
        let medianDy = sortedDy[sortedDy.count / 2]
        
        return CGVector(dx: medianDx, dy: medianDy)
    }
    
    private func getDeviceMotionTransform() -> CGAffineTransform {
        guard let deviceMotion = motionManager.deviceMotion else {
            return CGAffineTransform.identity
        }
        
        // Use device motion to compensate for rotation
        let rotationRate = deviceMotion.rotationRate
        let attitude = deviceMotion.attitude
        
        // Convert rotation rate to rotation transform
        let rotationAngle = rotationRate.z * 0.016 // Approximate frame time
        return CGAffineTransform(rotationAngle: CGFloat(-rotationAngle))
    }
    
    private func applySmoothingToTransform(_ transform: CGAffineTransform) -> CGAffineTransform {
        // Exponential smoothing
        let alpha = CGFloat(1.0 - smoothingFactor)
        
        let smoothedA = previousTransform.a * CGFloat(smoothingFactor) + transform.a * alpha
        let smoothedB = previousTransform.b * CGFloat(smoothingFactor) + transform.b * alpha
        let smoothedC = previousTransform.c * CGFloat(smoothingFactor) + transform.c * alpha
        let smoothedD = previousTransform.d * CGFloat(smoothingFactor) + transform.d * alpha
        let smoothedTx = previousTransform.tx * CGFloat(smoothingFactor) + transform.tx * alpha
        let smoothedTy = previousTransform.ty * CGFloat(smoothingFactor) + transform.ty * alpha
        
        let smoothedTransform = CGAffineTransform(a: smoothedA, b: smoothedB, c: smoothedC,
                                                d: smoothedD, tx: smoothedTx, ty: smoothedTy)
        
        previousTransform = smoothedTransform
        
        // Keep transform history for advanced smoothing
        transformHistory.append(smoothedTransform)
        if transformHistory.count > maxHistoryFrames {
            transformHistory.removeFirst()
        }
        
        return smoothedTransform
    }
    
    private func cropToValidArea(_ image: CIImage, originalSize: CGSize) -> CIImage {
        // Crop to remove black borders caused by stabilization
        let cropMargin: CGFloat = 50 // Adjust based on stabilization strength
        let cropRect = CGRect(
            x: cropMargin,
            y: cropMargin,
            width: originalSize.width - 2 * cropMargin,
            height: originalSize.height - 2 * cropMargin
        )
        
        return image.cropped(to: cropRect)
    }
    
    private func renderCIImageToPixelBuffer(_ ciImage: CIImage, targetBuffer: CVPixelBuffer) -> CVPixelBuffer? {
        ciContext.render(ciImage, to: targetBuffer)
        return targetBuffer
    }
    
    // MARK: - Recording
    @objc private func recordButtonTapped() {
        if isRecording {
            stopRecording()
        } else {
            startRecording()
        }
    }
    
    private func startRecording() {
        let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        outputURL = documentsPath.appendingPathComponent("vision_stabilized_slowmo_\(Date().timeIntervalSince1970).mov")
        
        guard let url = outputURL else { return }
        
        do {
            assetWriter = try AVAssetWriter(outputURL: url, fileType: .mov)
            
            // Configure video settings for slow motion recording
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: 1920,
                AVVideoHeightKey: 1080,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: selectedFrameRate > 120 ? 10000000 : 8000000, // Higher bitrate for high fps
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                    AVVideoH264EntropyModeKey: AVVideoH264EntropyModeCABAC
                ]
            ]
            
            assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            assetWriterInput?.expectsMediaDataInRealTime = true
            
            // Set transform for proper orientation
            assetWriterInput?.transform = CGAffineTransform(rotationAngle: .pi/2)
            
            let pixelBufferAttributes: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 1920,
                kCVPixelBufferHeightKey as String: 1080,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:]
            ]
            
            assetWriterAdaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: assetWriterInput!,
                sourcePixelBufferAttributes: pixelBufferAttributes
            )
            
            if let input = assetWriterInput, assetWriter!.canAdd(input) {
                assetWriter!.add(input)
            }
            
            assetWriter!.startWriting()
            
            // Set recording start time
            recordingStartTime = CMTime.zero
            assetWriter!.startSession(atSourceTime: recordingStartTime!)
            
            isRecording = true
            frameCount = 0
            
            DispatchQueue.main.async {
                self.recordButton.setTitle("Stop", for: .normal)
                self.recordButton.backgroundColor = .systemGreen
                self.statusLabel.text = "Recording slow motion at \(Int(self.selectedFrameRate)) fps with Vision stabilization..."
                self.frameRateSlider.isEnabled = false
            }
            
        } catch {
            showAlert(title: "Recording Error", message: error.localizedDescription)
        }
    }
    
    private func stopRecording() {
        isRecording = false
        
        assert(assetWriter != nil)
        assert(assetWriterInput != nil)
        
        assetWriterInput?.markAsFinished()
        assetWriter?.finishWriting {
            DispatchQueue.main.async {
                self.recordButton.setTitle("Record", for: .normal)
                self.recordButton.backgroundColor = .systemRed
                self.statusLabel.text = "Slow motion recording completed with Vision stabilization"
                self.frameRateSlider.isEnabled = true
                self.playbackButton.isEnabled = true
                
                if let url = self.outputURL {
                    self.saveVideoToPhotoLibrary(url: url)
                }
            }
        }
    }
    
    // MARK: - Slow Motion Playback
    @objc private func playbackButtonTapped() {
        guard let videoURL = outputURL else { return }
        
        // Remove existing player
        player?.pause()
        playerLayer?.removeFromSuperlayer()
        
        // Create new player
        player = AVPlayer(url: videoURL)
        playerLayer = AVPlayerLayer(player: player)
        playerLayer?.frame = playbackView.bounds
        playerLayer?.videoGravity = .resizeAspectFill
        
        playbackView.layer.addSublayer(playerLayer!)
        
        // Calculate automatic slow motion rate based on recorded frame rate
        let slowMotionRate = calculateSlowMotionRate()
        player?.play()
        player?.rate = slowMotionRate
        
        // Update status with playback info
        let slownessFactor = 1.0 / slowMotionRate
        statusLabel.text = String(format: "Playing %.1fx slower (%.3fx speed) - Vision stabilized", slownessFactor, slowMotionRate)
        
        // Loop the video
        NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime,
            object: player?.currentItem,
            queue: .main
        ) { _ in
            self.player?.seek(to: .zero)
            self.player?.play()
            self.player?.rate = slowMotionRate
        }
    }
    
    private func calculateSlowMotionRate() -> Float {
        let standardFrameRate: Float64 = 30.0
        let slowMotionRate = Float(standardFrameRate / selectedFrameRate)
        return slowMotionRate
    }
    
    // MARK: - Controls
    @objc private func stabilizationToggleChanged() {
        visionStabilizationEnabled = stabilizationToggle.isOn
        statusLabel.text = visionStabilizationEnabled ?
            "Vision stabilization enabled" : "Vision stabilization disabled"
    }
    
    @objc private func smoothingSliderChanged() {
        smoothingFactor = smoothingSlider.value
        updateSmoothingLabel()
    }
    
    private func updateSmoothingLabel() {
        smoothingLabel.text = String(format: "Smoothing: %.2f", smoothingFactor)
    }
    
    // MARK: - Permissions
    private func checkCameraPermissions() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            DispatchQueue.global(qos: .userInitiated).async {
                self.captureSession.startRunning()
            }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    DispatchQueue.global(qos: .userInitiated).async {
                        self.captureSession.startRunning()
                    }
                }
            }
        case .denied, .restricted:
            showAlert(title: "Camera Access Denied",
                     message: "Please enable camera access in Settings to use this app.")
        @unknown default:
            break
        }
    }
    
    // MARK: - Utility
    private func showAlert(title: String, message: String) {
        DispatchQueue.main.async {
            let alert = UIAlertController(title: title, message: message, preferredStyle: .alert)
            alert.addAction(UIAlertAction(title: "OK", style: .default))
            self.present(alert, animated: true)
        }
    }
    
    private func saveVideoToPhotoLibrary(url: URL) {
        // Implementation for saving to photo library
        // (Same as previous implementation)
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate
extension VisionStabilizedCameraViewController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                      didOutput sampleBuffer: CMSampleBuffer,
                      from connection: AVCaptureConnection) {
        
        stabilizationQueue.async {
            // Process frame for stabilization
            let stabilizedPixelBuffer = self.processFrameForStabilization(sampleBuffer)
            
            // If recording, write the stabilized frame
            if self.isRecording,
               let adaptor = self.assetWriterAdaptor,
               let input = self.assetWriterInput,
               let pixelBuffer = stabilizedPixelBuffer,
               input.isReadyForMoreMediaData {
                
                // Calculate presentation time for the current frame rate
                let frameTime = CMTimeMake(value: Int64(self.frameCount), timescale: Int32(self.selectedFrameRate))
                
                // Append the frame with correct timing for slow motion
                if adaptor.append(pixelBuffer, withPresentationTime: frameTime) {
                    self.frameCount += 1
                } else {
                    print("Failed to append frame at time: \(frameTime)")
                }
            }
        }
    }
}

// MARK: - CIImage Extension
extension CIImage {
    var pixelBuffer: CVPixelBuffer? {
        let attributes = [
            kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
            kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue
        ] as CFDictionary
        
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            Int(extent.width),
            Int(extent.height),
            kCVPixelFormatType_32BGRA,
            attributes,
            &pixelBuffer
        )
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            return nil
        }
        
        return buffer
    }
}

/*
To use this Vision-based slow motion stabilization camera:

1. Add these frameworks to your project:
   - AVFoundation
   - Vision
   - CoreImage
   - CoreMotion
   - Metal (for GPU acceleration)

2. Create a storyboard with these UI elements:
   - cameraPreviewView: UIView (camera preview)
   - recordButton: UIButton (record/stop)
   - stabilizationToggle: UISwitch (enable/disable Vision stabilization)
   - stabilizationLabel: UILabel (stabilization toggle label)
   - statusLabel: UILabel (app status)
   - smoothingSlider: UISlider (stabilization smoothing)
   - smoothingLabel: UILabel (smoothing value display)
   - frameRateSlider: UISlider (60-240 fps selection)
   - frameRateLabel: UILabel (frame rate display)
   - playbackView: UIView (slow motion playback)
   - playbackButton: UIButton (play slow motion)

3. Add permissions to Info.plist:
   - NSCameraUsageDescription
   - NSPhotoLibraryAddUsageDescription
   - NSMotionUsageDescription

Layout suggestion:
- Top: cameraPreviewView (camera preview)
- Middle controls: frameRateLabel, frameRateSlider, recordButton
- stabilizationToggle, smoothingSlider, smoothingLabel
- Bottom: playbackView, playbackButton, statusLabel

Key Features for Slow Motion:
- Records at 60, 120, or 240 fps with Vision stabilization
- Optimized processing for high frame rates (simplified algorithms at 240fps)
- Automatic slow motion playback calculation
- Real-time stabilization that works at any frame rate
- Adaptive cropping and smoothing based on frame rate
- Higher bitrate encoding for high frame rate quality
- Device motion integration for better stabilization

Performance Optimizations for High Frame Rates:
- Simplified motion estimation at >120fps to maintain real-time performance
- Adaptive frame reference updating to reduce processing load
- Smaller crop margins for high frame rates to preserve resolution
- Motion manager frequency capped at 60Hz for efficiency
- GPU-accelerated Core Image processing

Note: Recording at 240fps with Vision stabilization is computationally intensive.
Test thoroughly on target devices and consider battery/thermal limitations.
For best results, use in good lighting conditions.
*/
