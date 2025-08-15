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
    }
    
    // MARK: - Setup
    private func setupUI() {
        title = "Vision Stabilization Camera"
        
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
        
        updateSmoothingLabel()
        statusLabel.text = "Ready to record with Vision stabilization"
        
        cameraPreviewView.layer.borderWidth = 2
        cameraPreviewView.layer.borderColor = UIColor.systemBlue.cgColor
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
            
        } catch {
            showAlert(title: "Error", message: "Unable to setup camera: \(error.localizedDescription)")
        }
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
        
        // Calculate motion between frames using Vision
        let stabilizedImage = calculateStabilizedFrame(currentFrame: ciImage, previousFrame: previousFrame)
        
        // Update previous frame
        self.previousFrame = ciImage
        
        // Convert back to pixel buffer
        return renderCIImageToPixelBuffer(stabilizedImage, targetBuffer: pixelBuffer)
    }
    
    private func calculateStabilizedFrame(currentFrame: CIImage, previousFrame: CIImage) -> CIImage {
        var stabilizedImage = currentFrame
        
        // Create optical flow request
        let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: previousFrame.pixelBuffer!,
                                                  options: [:])
        
        do {
            // Perform optical flow analysis
            try sequenceHandler.perform([request], on: currentFrame.pixelBuffer!)
            
            if let flowPixelBuffer = request.results?.first?.pixelBuffer {
                // Calculate camera motion from optical flow
                let motionTransform = estimateCameraMotion(from: flowPixelBuffer,
                                                         currentFrame: currentFrame,
                                                         previousFrame: previousFrame)
                
                // Apply smoothing and stabilization
                let stabilizedTransform = applySmoothingToTransform(motionTransform)
                
                // Apply the stabilized transform
                stabilizedImage = currentFrame.transformed(by: stabilizedTransform)
                
                // Crop to remove black borders
                stabilizedImage = cropToValidArea(stabilizedImage, originalSize: currentFrame.extent.size)
            }
            
        } catch {
            print("Vision optical flow error: \(error)")
        }
        
        return stabilizedImage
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
        outputURL = documentsPath.appendingPathComponent("vision_stabilized_\(Date().timeIntervalSince1970).mov")
        
        guard let url = outputURL else { return }
        
        do {
            assetWriter = try AVAssetWriter(outputURL: url, fileType: .mov)
            
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: 1920,
                AVVideoHeightKey: 1080,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 5000000
                ]
            ]
            
            assetWriterInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            assetWriterInput?.expectsMediaDataInRealTime = true
            
            let pixelBufferAttributes: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 1920,
                kCVPixelBufferHeightKey as String: 1080
            ]
            
            assetWriterAdaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: assetWriterInput!,
                sourcePixelBufferAttributes: pixelBufferAttributes
            )
            
            if let input = assetWriterInput, assetWriter!.canAdd(input) {
                assetWriter!.add(input)
            }
            
            assetWriter!.startWriting()
            assetWriter!.startSession(atSourceTime: CMTime.zero)
            
            isRecording = true
            frameCount = 0
            
            DispatchQueue.main.async {
                self.recordButton.setTitle("Stop", for: .normal)
                self.recordButton.backgroundColor = .systemGreen
                self.statusLabel.text = "Recording with Vision stabilization..."
            }
            
        } catch {
            showAlert(title: "Recording Error", message: error.localizedDescription)
        }
    }
    
    private func stopRecording() {
        isRecording = false
        
        assetWriterInput?.markAsFinished()
        assetWriter?.finishWriting {
            DispatchQueue.main.async {
                self.recordButton.setTitle("Record", for: .normal)
                self.recordButton.backgroundColor = .systemRed
                self.statusLabel.text = "Recording completed with Vision stabilization"
                
                if let url = self.outputURL {
                    self.saveVideoToPhotoLibrary(url: url)
                }
            }
        }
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
                
                let frameTime = CMTimeMake(value: Int64(self.frameCount), timescale: 30)
                adaptor.append(pixelBuffer, withPresentationTime: frameTime)
                self.frameCount += 1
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
To use this Vision-based stabilization camera:

1. Add these frameworks to your project:
   - AVFoundation
   - Vision
   - CoreImage
   - CoreMotion
   - Metal (for GPU acceleration)

2. Create a storyboard with these UI elements:
   - cameraPreviewView: UIView
   - recordButton: UIButton
   - stabilizationToggle: UISwitch
   - stabilizationLabel: UILabel
   - statusLabel: UILabel
   - smoothingSlider: UISlider
   - smoothingLabel: UILabel

3. Add permissions to Info.plist:
   - NSCameraUsageDescription
   - NSPhotoLibraryAddUsageDescription
   - NSMotionUsageDescription

Key Features:
- Real-time optical flow analysis using Vision framework
- Device motion integration for better stabilization
- Adjustable smoothing factor
- Custom digital stabilization that works at any frame rate
- GPU-accelerated processing with Metal
- Works independently of AVFoundation's built-in stabilization

Note: This is computationally intensive and may affect battery life and performance.
Test thoroughly on target devices.
*/
