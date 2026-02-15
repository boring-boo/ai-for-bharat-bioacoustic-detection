# Design Document: Bioacoustic Event Detection System

## Overview

The bioacoustic event detection system is a cloud-based multi-label audio classification pipeline designed for Indian rural and forest environments. The system processes continuous environmental audio recordings to detect and temporally localize multiple overlapping sound events (wildlife vocalizations, weather, human activity) using lightweight neural networks and synthetic data augmentation.

The architecture follows a modular pipeline design:
1. Audio preprocessing converts raw recordings to log-mel spectrograms
2. A convolutional neural network performs multi-label event detection
3. Synthetic data augmentation addresses limited labeled datasets
4. Post-processing extracts structured event reports
5. AWS cloud infrastructure provides scalable storage, training, and inference

The system prioritizes computational efficiency for deployment in resource-constrained contexts while maintaining detection accuracy for overlapping acoustic events.

## Architecture

### System Components

```mermaid
graph TB
    A[Audio Input] --> B[Audio Processor]
    B --> C[Event Detector CNN]
    C --> D[Post Processor]
    D --> E[JSON/CSV Output]
    
    F[Training Data] --> G[Data Augmenter]
    G --> H[Model Training]
    H --> C
    
    I[AWS S3] --> B
    I --> F
    H --> I
    C --> J[AWS SageMaker]
    K[AWS Lambda] --> C
    
    style C fill:#f9f,stroke:#333,stroke-width:2px
    style I fill:#ff9,stroke:#333,stroke-width:2px
```

### Component Responsibilities

**Audio Processor**
- Accepts WAV/MP3 audio files
- Resamples to 22050 Hz
- Segments long audio into 10-second windows with 2-second overlap
- Computes log-mel spectrograms (128 mel bands, 512 FFT window, 256 hop length)
- Normalizes spectrograms to zero mean and unit variance

**Event Detector (CNN)**
- Lightweight convolutional architecture (<500K parameters)
- Input: Log-mel spectrogram (128 x time_frames)
- Output: Multi-label probability vector (20+ event classes)
- Architecture: 3 convolutional blocks + global pooling + dense layers
- Activation: Sigmoid for multi-label classification
- Trained with binary cross-entropy loss

**Data Augmenter**
- Loads single-label audio samples from dataset
- Randomly selects 2-4 samples for mixing
- Applies random amplitude scaling (0.3-1.0) to each sample
- Sums waveforms to create overlapping audio
- Generates corresponding multi-hot label vectors
- Produces augmented training dataset with 5x expansion ratio

**Post Processor**
- Applies confidence threshold (default 0.5, configurable)
- Performs temporal smoothing using median filter (window size 3 frames)
- Merges consecutive detections into events with start/end timestamps
- Formats output as JSON or CSV with metadata
- Converts frame indices to time in seconds

**Cloud Infrastructure**
- AWS S3: Stores audio files, model artifacts, results
- AWS SageMaker: Hosts training jobs and inference endpoints
- AWS Lambda: Provides serverless inference for lightweight requests
- IAM: Manages access control and permissions

## Data Flow Pipeline

### Training Pipeline

```
1. Raw Audio Files (S3)
   ↓
2. Data Augmenter
   - Load single-label samples
   - Generate synthetic overlaps
   - Create multi-label training set
   ↓
3. Audio Processor
   - Convert to spectrograms
   - Normalize features
   ↓
4. Model Training (SageMaker)
   - Train CNN with binary cross-entropy
   - Validate on held-out overlapping samples
   - Save best model checkpoint
   ↓
5. Model Artifacts (S3)
```

### Inference Pipeline

```
1. Audio Input (S3 or API)
   ↓
2. Audio Processor
   - Resample to 22050 Hz
   - Segment into 10s windows
   - Compute log-mel spectrograms
   ↓
3. Event Detector (SageMaker/Lambda)
   - Load model from S3
   - Run inference on spectrograms
   - Output probability vectors
   ↓
4. Post Processor
   - Apply threshold
   - Temporal smoothing
   - Merge consecutive frames
   - Format as events
   ↓
5. Output (JSON/CSV to S3 or API response)
```

## Components and Interfaces

### Audio Processor Interface

```python
class AudioProcessor:
    def __init__(self, sample_rate=22050, n_mels=128, n_fft=512, hop_length=256):
        """Initialize audio processor with spectrogram parameters"""
        
    def load_audio(self, file_path: str) -> np.ndarray:
        """Load audio file and resample to target sample rate"""
        
    def segment_audio(self, audio: np.ndarray, segment_length=10.0, overlap=2.0) -> List[np.ndarray]:
        """Segment long audio into overlapping windows"""
        
    def compute_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Compute log-mel spectrogram from audio waveform"""
        
    def normalize_spectrogram(self, spectrogram: np.ndarray) -> np.ndarray:
        """Normalize spectrogram to zero mean and unit variance"""
        
    def process_file(self, file_path: str) -> List[np.ndarray]:
        """End-to-end processing: load, segment, compute spectrograms"""
```

### Event Detector Interface

```python
class EventDetector:
    def __init__(self, num_classes=20, model_path=None):
        """Initialize CNN model, load weights if provided"""
        
    def build_model(self, input_shape: Tuple[int, int]) -> Model:
        """Build lightweight CNN architecture"""
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray, epochs=50) -> History:
        """Train model with binary cross-entropy loss"""
        
    def predict(self, spectrograms: np.ndarray) -> np.ndarray:
        """Run inference and return probability vectors"""
        
    def save_model(self, path: str):
        """Save model weights and architecture"""
        
    def load_model(self, path: str):
        """Load model weights from file"""
```

### Data Augmenter Interface

```python
class DataAugmenter:
    def __init__(self, base_dataset_path: str, num_synthetic=1000):
        """Initialize with path to single-label audio samples"""
        
    def load_samples(self) -> Dict[str, List[np.ndarray]]:
        """Load audio samples organized by class label"""
        
    def mix_samples(self, samples: List[np.ndarray], 
                    amplitudes: List[float]) -> np.ndarray:
        """Mix multiple audio samples with specified amplitudes"""
        
    def generate_synthetic_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate one synthetic overlapping sample with multi-hot label"""
        
    def generate_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate complete synthetic dataset"""
        
    def save_dataset(self, output_path: str):
        """Save synthetic dataset and metadata"""
```

### Post Processor Interface

```python
class PostProcessor:
    def __init__(self, class_labels: List[str], confidence_threshold=0.5, 
                 smoothing_window=3, frame_duration=0.023):
        """Initialize with class labels and processing parameters"""
        
    def apply_threshold(self, predictions: np.ndarray) -> np.ndarray:
        """Apply confidence threshold to predictions"""
        
    def temporal_smoothing(self, predictions: np.ndarray) -> np.ndarray:
        """Apply median filter for temporal smoothing"""
        
    def extract_events(self, predictions: np.ndarray) -> List[Dict]:
        """Extract events from frame-level predictions"""
        
    def format_json(self, events: List[Dict], metadata: Dict) -> str:
        """Format events as JSON with metadata"""
        
    def format_csv(self, events: List[Dict]) -> str:
        """Format events as CSV"""
```

### Cloud Infrastructure Interface

```python
class CloudInfrastructure:
    def __init__(self, s3_bucket: str, sagemaker_role: str):
        """Initialize AWS clients and configuration"""
        
    def upload_to_s3(self, local_path: str, s3_key: str) -> bool:
        """Upload file to S3 with retry logic"""
        
    def download_from_s3(self, s3_key: str, local_path: str) -> bool:
        """Download file from S3"""
        
    def deploy_model(self, model_path: str, endpoint_name: str) -> str:
        """Deploy model to SageMaker endpoint"""
        
    def invoke_endpoint(self, endpoint_name: str, data: np.ndarray) -> np.ndarray:
        """Invoke SageMaker endpoint for inference"""
        
    def create_lambda_function(self, function_name: str, code_path: str) -> str:
        """Create Lambda function for serverless inference"""
```

## Data Models

### Audio Segment

```python
@dataclass
class AudioSegment:
    waveform: np.ndarray          # Audio samples
    sample_rate: int              # Sampling rate in Hz
    start_time: float             # Start time in original file (seconds)
    duration: float               # Duration in seconds
    file_path: str                # Source file path
```

### Spectrogram

```python
@dataclass
class Spectrogram:
    features: np.ndarray          # Log-mel spectrogram (n_mels x time_frames)
    n_mels: int                   # Number of mel bands
    hop_length: int               # Hop length in samples
    sample_rate: int              # Original sample rate
    duration: float               # Duration in seconds
```

### Event

```python
@dataclass
class Event:
    label: str                    # Event class label
    start_time: float             # Start time in seconds
    end_time: float               # End time in seconds
    confidence: float             # Confidence score (0-1)
    
    def duration(self) -> float:
        return self.end_time - self.start_time
```

### Detection Result

```python
@dataclass
class DetectionResult:
    audio_file: str               # Source audio filename
    events: List[Event]           # Detected events
    processing_time: float        # Processing duration in seconds
    model_version: str            # Model version identifier
    timestamp: datetime           # Processing timestamp
    parameters: Dict              # Processing parameters used
    
    def to_json(self) -> str:
        """Serialize to JSON format"""
        
    def to_csv_rows(self) -> List[List[str]]:
        """Convert to CSV rows"""
```

### Training Configuration

```python
@dataclass
class TrainingConfig:
    num_classes: int              # Number of event classes
    batch_size: int               # Training batch size
    epochs: int                   # Number of training epochs
    learning_rate: float          # Initial learning rate
    validation_split: float       # Validation data fraction
    augmentation_ratio: int       # Synthetic samples per original
    model_architecture: str       # Model architecture identifier
    
    def validate(self) -> bool:
        """Validate configuration parameters"""
```

## Model Architecture

### CNN Architecture Details

```
Input: Log-mel spectrogram (128 x T)

Block 1:
  Conv2D(32 filters, 3x3, padding='same') + BatchNorm + ReLU
  Conv2D(32 filters, 3x3, padding='same') + BatchNorm + ReLU
  MaxPooling2D(2x2)
  Dropout(0.25)

Block 2:
  Conv2D(64 filters, 3x3, padding='same') + BatchNorm + ReLU
  Conv2D(64 filters, 3x3, padding='same') + BatchNorm + ReLU
  MaxPooling2D(2x2)
  Dropout(0.25)

Block 3:
  Conv2D(128 filters, 3x3, padding='same') + BatchNorm + ReLU
  Conv2D(128 filters, 3x3, padding='same') + BatchNorm + ReLU
  GlobalAveragePooling2D()
  Dropout(0.5)

Output:
  Dense(num_classes, activation='sigmoid')

Total parameters: ~450K
Loss: Binary cross-entropy
Optimizer: Adam (lr=0.001)
Metrics: Mean average precision, F1-score per class
```

### Training Strategy

- Initialize with random weights (no pre-training required)
- Train on synthetic overlapping samples generated by Data Augmenter
- Use class weights to handle imbalanced datasets
- Early stopping based on validation mean average precision
- Learning rate reduction on plateau
- Save best model checkpoint based on validation performance

## AWS Deployment Architecture

### Storage (S3)

```
s3://bioacoustic-detection/
├── raw-audio/
│   ├── 2024-01-15/
│   │   ├── location-A/
│   │   └── location-B/
│   └── 2024-01-16/
├── processed/
│   ├── spectrograms/
│   └── results/
├── models/
│   ├── v1.0/
│   │   ├── model.h5
│   │   └── config.json
│   └── v1.1/
└── training-data/
    ├── single-label/
    └── synthetic/
```

### Training (SageMaker)

- Use SageMaker Training Jobs for model training
- Instance type: ml.p3.2xlarge (GPU) or ml.m5.xlarge (CPU for lightweight model)
- Training script packaged as Docker container
- Hyperparameter tuning with SageMaker Automatic Model Tuning
- Training data loaded from S3
- Model artifacts saved back to S3

### Inference (SageMaker + Lambda)

**SageMaker Endpoint:**
- For batch processing and high-throughput scenarios
- Instance type: ml.t2.medium (cost-effective for lightweight model)
- Auto-scaling based on request volume
- Model loaded from S3 on endpoint creation

**Lambda Function:**
- For on-demand, low-latency inference
- Timeout: 5 minutes
- Memory: 3GB
- Triggered by S3 uploads or API Gateway
- Model loaded from S3 into /tmp directory

### API Gateway (Optional)

- REST API for inference requests
- POST /detect endpoint accepts audio files
- Returns JSON detection results
- Integrates with Lambda for serverless execution

## Input and Output Formats

### Input Format

**Audio Files:**
- Formats: WAV (preferred), MP3
- Sample rate: Any (resampled to 22050 Hz)
- Channels: Mono (stereo converted to mono)
- Duration: Any (segmented into 10s windows)
- Bit depth: 16-bit or 24-bit

**API Request (JSON):**
```json
{
  "audio_file": "s3://bucket/path/to/audio.wav",
  "confidence_threshold": 0.5,
  "output_format": "json",
  "parameters": {
    "n_mels": 128,
    "smoothing_window": 3
  }
}
```

### Output Format

**JSON Output:**
```json
{
  "audio_file": "recording_2024-01-15_10-30.wav",
  "processing_time": 1.23,
  "model_version": "v1.0",
  "timestamp": "2024-01-15T10:35:22Z",
  "parameters": {
    "confidence_threshold": 0.5,
    "n_mels": 128,
    "smoothing_window": 3
  },
  "events": [
    {
      "label": "bird_species_1",
      "start_time": 2.34,
      "end_time": 4.56,
      "confidence": 0.87
    },
    {
      "label": "insect_chirping",
      "start_time": 2.50,
      "end_time": 8.20,
      "confidence": 0.72
    },
    {
      "label": "wind",
      "start_time": 0.00,
      "end_time": 10.00,
      "confidence": 0.65
    }
  ]
}
```

**CSV Output:**
```csv
audio_file,label,start_time,end_time,confidence,model_version
recording_2024-01-15_10-30.wav,bird_species_1,2.34,4.56,0.87,v1.0
recording_2024-01-15_10-30.wav,insect_chirping,2.50,8.20,0.72,v1.0
recording_2024-01-15_10-30.wav,wind,0.00,10.00,0.65,v1.0
```


## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Audio Processing Properties

**Property 1: Format acceptance**
*For any* audio file in WAV or MP3 format with valid audio data, the Audio_Processor should successfully load and process it without errors.
**Validates: Requirements 1.1**

**Property 2: Resampling consistency**
*For any* audio input with sample rate different from 22050 Hz, the Audio_Processor should output audio resampled to exactly 22050 Hz.
**Validates: Requirements 1.2**

**Property 3: Segmentation correctness**
*For any* audio longer than 10 seconds, the Audio_Processor should segment it into windows where each window is 10 seconds long (except possibly the last), and consecutive windows overlap by exactly 2 seconds.
**Validates: Requirements 1.3**

**Property 4: Spectrogram shape invariant**
*For any* audio segment, the computed log-mel spectrogram should have exactly 128 mel bands in the frequency dimension.
**Validates: Requirements 1.4**

**Property 5: Input validation and error reporting**
*For any* corrupted, unreadable, or invalid audio input, the System should return a descriptive error message indicating the specific validation failure without crashing.
**Validates: Requirements 1.5, 10.4, 10.5**

### Model Detection Properties

**Property 6: Output shape consistency**
*For any* log-mel spectrogram input, the Event_Detector should output a probability vector with length equal to the configured number of event classes.
**Validates: Requirements 2.1**

**Property 7: Checkpoint round-trip preservation**
*For any* trained model state, saving to checkpoint then loading from checkpoint should preserve the model weights (predictions on the same input should be identical).
**Validates: Requirements 5.5**

### Data Augmentation Properties

**Property 8: Multi-label sample generation**
*For any* set of single-label audio samples, the Data_Augmenter should combine them to produce multi-label samples where the label vector contains multiple active classes.
**Validates: Requirements 3.1**

**Property 9: Mixing cardinality**
*For any* generated synthetic sample, it should be composed of between 2 and 4 source audio samples mixed together.
**Validates: Requirements 3.2**

**Property 10: Dataset expansion ratio**
*For any* base dataset of N single-label samples, the Data_Augmenter should generate at least 5N synthetic multi-label samples.
**Validates: Requirements 3.4**

**Property 11: Metadata completeness**
*For any* synthetic sample generated by the Data_Augmenter, metadata should exist that maps it to all source component samples used in its creation.
**Validates: Requirements 3.5**

### Post-Processing Properties

**Property 12: Threshold filtering**
*For any* raw prediction array with confidence threshold T, the Post_Processor should filter out all predictions with confidence below T, including the edge case where all predictions are below threshold (returning empty event list).
**Validates: Requirements 4.1, 2.5**

**Property 13: Temporal smoothing removes isolated predictions**
*For any* prediction sequence with isolated single-frame detections surrounded by non-detections, temporal smoothing should remove those isolated predictions.
**Validates: Requirements 4.2**

**Property 14: Consecutive frame merging**
*For any* sequence of consecutive frames containing the same event class above threshold, the Post_Processor should merge them into a single event with start time from the first frame and end time from the last frame.
**Validates: Requirements 4.3**

**Property 15: JSON output structure**
*For any* set of detected events, the JSON output should contain all required fields (label, start_time, end_time, confidence) for each event, plus metadata fields (audio_file, processing_time, model_version, timestamp, parameters).
**Validates: Requirements 4.4, 8.1, 8.2**

**Property 16: CSV output structure**
*For any* set of detected events, the CSV output should contain headers and rows with comma-separated values for all event fields.
**Validates: Requirements 4.5**

**Property 17: Batch CSV aggregation**
*For any* batch of multiple audio files processed, the summary CSV should contain all detections from all files aggregated into a single file.
**Validates: Requirements 8.3**

**Property 18: Timestamp precision**
*For any* event timestamp, it should be formatted in seconds with exactly 3 decimal places (millisecond precision).
**Validates: Requirements 8.4**

**Property 19: Chronological event ordering**
*For any* list of detected events, they should be sorted in ascending order by start_time.
**Validates: Requirements 8.5**

### Configuration Properties

**Property 20: Threshold range validation**
*For any* confidence threshold value, the Event_Detector should accept values between 0.1 and 0.9 inclusive, and reject values outside this range with a validation error.
**Validates: Requirements 9.1**

**Property 21: Spectrogram parameter configurability**
*For any* valid combination of spectrogram parameters (n_mels, hop_length, window_size), the Audio_Processor should accept and apply them to generate spectrograms with the specified characteristics.
**Validates: Requirements 9.2**

**Property 22: Smoothing window configurability**
*For any* valid temporal smoothing window size, the Post_Processor should accept and apply it during temporal smoothing.
**Validates: Requirements 9.3**

**Property 23: Configuration validation**
*For any* invalid configuration parameter (out of range, wrong type, missing required field), the System should reject it and provide a validation error message.
**Validates: Requirements 9.5**

### Cloud Infrastructure Properties

**Property 24: S3 key structure**
*For any* audio file uploaded with date and location metadata, the S3 key should follow the organized folder structure pattern: raw-audio/{date}/{location}/{filename}.
**Validates: Requirements 6.1**

**Property 25: Retry with exponential backoff**
*For any* cloud service operation that fails, the System should retry up to 3 times with exponentially increasing delays between attempts.
**Validates: Requirements 6.3, 10.3**

**Property 26: Operation audit logging**
*For any* storage operation performed, the Cloud_Infrastructure should create an audit log entry recording the operation details.
**Validates: Requirements 6.5**

**Property 27: Inference error handling**
*For any* inference request that fails, the System should return an error response with diagnostic information without crashing.
**Validates: Requirements 7.5, 10.2**

### Robustness Properties

**Property 28: Batch processing resilience**
*For any* batch of audio files where some files fail to process, the System should log errors for failed files and continue processing the remaining files successfully.
**Validates: Requirements 10.1**

## Error Handling

### Error Categories

**Input Validation Errors:**
- Invalid audio format (not WAV/MP3)
- Corrupted audio data
- Unsupported sample rate or bit depth
- Empty or zero-duration audio
- Invalid configuration parameters

**Processing Errors:**
- Spectrogram computation failure
- Model inference failure
- Insufficient memory for large files
- Numerical instability in computations

**Cloud Infrastructure Errors:**
- S3 upload/download failures
- SageMaker endpoint unavailable
- Lambda timeout
- Authentication/authorization failures
- Network connectivity issues

### Error Handling Strategy

**Validation Layer:**
- Validate all inputs before processing
- Return descriptive error messages with specific failure reasons
- Use type checking and range validation for configuration parameters
- Fail fast on invalid inputs to avoid wasted computation

**Retry Logic:**
- Apply exponential backoff retry for transient cloud service failures
- Maximum 3 retry attempts with delays: 1s, 2s, 4s
- Log each retry attempt with failure reason
- Return final error after exhausting retries

**Graceful Degradation:**
- Continue batch processing when individual files fail
- Log errors with context (filename, timestamp, error type)
- Collect all errors and report at end of batch
- Partial results are valid and useful

**Error Response Format:**
```json
{
  "success": false,
  "error": {
    "type": "ValidationError",
    "message": "Invalid audio format: expected WAV or MP3, got FLAC",
    "file": "recording.flac",
    "timestamp": "2024-01-15T10:35:22Z"
  }
}
```

### Logging Strategy

- Log all errors with ERROR level
- Log retry attempts with WARNING level
- Log successful operations with INFO level
- Include contextual information: file paths, timestamps, parameters
- Use structured logging (JSON format) for easy parsing
- Store logs in CloudWatch for AWS deployments

## Testing Strategy

### Dual Testing Approach

The system requires both unit testing and property-based testing for comprehensive coverage:

**Unit Tests:**
- Specific examples demonstrating correct behavior
- Edge cases (empty audio, single-frame events, boundary conditions)
- Error conditions (corrupted files, invalid parameters)
- Integration points between components
- AWS service mocking for cloud infrastructure

**Property-Based Tests:**
- Universal properties that hold for all inputs
- Comprehensive input coverage through randomization
- Minimum 100 iterations per property test
- Each test references its design document property

### Property-Based Testing Configuration

**Testing Library:** Use `hypothesis` for Python (or `fast-check` for TypeScript/JavaScript)

**Test Configuration:**
- Minimum 100 iterations per property test
- Randomized input generation for audio, spectrograms, predictions
- Shrinking enabled to find minimal failing examples
- Seed-based reproducibility for debugging

**Test Tagging Format:**
Each property-based test must include a comment tag:
```python
# Feature: bioacoustic-event-detection, Property 3: Segmentation correctness
@given(audio=audio_strategy(min_duration=11.0, max_duration=120.0))
def test_segmentation_correctness(audio):
    segments = audio_processor.segment_audio(audio)
    # Verify segmentation properties...
```

### Test Coverage by Component

**Audio Processor:**
- Unit tests: Specific audio files (10s, 30s, 1min), edge cases (empty, very short)
- Property tests: Properties 1-5 (format acceptance, resampling, segmentation, spectrogram shape, error handling)

**Event Detector:**
- Unit tests: Known spectrograms with expected outputs, model architecture validation
- Property tests: Properties 6-7 (output shape, checkpoint preservation)

**Data Augmenter:**
- Unit tests: Specific mixing examples, metadata structure
- Property tests: Properties 8-11 (multi-label generation, mixing cardinality, expansion ratio, metadata)

**Post Processor:**
- Unit tests: Specific prediction patterns, format examples
- Property tests: Properties 12-19 (threshold filtering, smoothing, merging, output formats, ordering)

**Configuration:**
- Unit tests: Valid configuration examples
- Property tests: Properties 20-23 (validation, configurability)

**Cloud Infrastructure:**
- Unit tests: Mocked AWS service calls, specific S3 key examples
- Property tests: Properties 24-27 (S3 structure, retry logic, logging, error handling)

**Robustness:**
- Unit tests: Specific failure scenarios
- Property tests: Property 28 (batch resilience)

### Integration Testing

- End-to-end pipeline tests with real audio files
- AWS integration tests with test S3 buckets and SageMaker endpoints
- Performance benchmarks on representative audio samples
- Load testing for inference endpoints

### Test Data

**Real Audio Samples:**
- Collect diverse Indian wildlife recordings (birds, insects, mammals)
- Include various environmental conditions (rain, wind, human activity)
- Label with ground truth for validation

**Synthetic Test Data:**
- Generate audio with known properties for deterministic testing
- Create edge cases programmatically (silence, pure tones, noise)
- Use property-based testing libraries to generate random valid inputs

**Validation Dataset:**
- Hold out 20% of labeled data for validation
- Include overlapping events for multi-label evaluation
- Ensure geographic and temporal diversity
