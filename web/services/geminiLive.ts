
import { GoogleGenAI, LiveServerMessage, Modality, Type, FunctionDeclaration } from '@google/genai';
import { createPcmBlob, decodeAudioData, blobToBase64 } from './audioUtils';
import { AppConfig, LogEntry } from '../types';
import RobotBridge from './robotBridge';

// A game tool's reply that says to call the next tool, or to speak, now: remind Gemini once if it hasn't.
const CALL_WATCH_MIN_MS = 4000;  // a call it should make: not before this long after the reply ...
const CALL_QUIET_MS = 3000;  // ... and only once it has been this long without speaking
const WATCH_MAX_MS = 30000;  // (still talking after this long: it's chatting with the person; leave it)
const LINE_WATCH_MS = 7000;  // a line it should say: no speech this long after the reply

// pupper_move's reply (or new_game's, when Pupper goes first) when Pupper stamps its move by itself once Gemini
// has said it (lab/board_game.py, SELF_STAMP: change both together). The app starts finish_move when that line
// has played, and passes its reply on as a note. (Told to say the move and then call finish_move, Gemini called
// it at once and said the move after the stamp: it doesn't talk between a reply and its next call, 2026-12-02.)
const SELF_STAMP_TOOLS = ['pupper_move', 'new_game'];
const GAME_TOOLS = ['new_game', 'pupper_move', 'finish_move'];
const SELF_STAMP_MARK = 'stamps your X by itself as soon as you';
const AUTO_FINISH_MAX_MS = 20000;  // no line from Gemini by then: start the stamp anyway
const AFTER_LINE_MS = 400;  // after its line has finished playing

// Pupper won: its song plays on Pupper's own speaker (lab/board_game.py, WIN_SONG; change the wording in both
// together). The laptop's mic would hear the lyrics as someone talking, so the app sends silence instead until
// it's over, then tells Gemini to offer a rematch.
const SONG_MARK = /Pupper's song plays on its speaker in (\d+) s, for (\d+) s/;


/**
 * Gemini's tools and system prompt come from the robot (GET /tools): they are
 * written in Python, in lab/ (lab/prompt.md, and the @tool functions). Every tool call is
 * sent back to the robot (POST /tools/<name>), and its {success, message} goes
 * to Gemini as the result. Only `speak` lives here: text-only models use it to
 * talk through the browser's speech synthesis.
 */
const SPEAK_TOOL: FunctionDeclaration = {
  name: 'speak',
  description: 'Speak a message out loud to the user via voice synthesis. Use this tool whenever you want to talk, reply, narrate actions, or converse.',
  parameters: {
    type: Type.OBJECT,
    properties: { text: { type: Type.STRING, description: 'The text message to synthesize and speak aloud.' } },
    required: ['text'],
  },
};

export function isAudioOutputModel(modelName: string): boolean {
  const name = modelName.toLowerCase();
  if (name.includes('robotics') || name.includes('er-2') || name.includes('er2')) {
    return false;
  }
  return true;
}

export class GeminiLiveService {
  private ai: GoogleGenAI | null = null;
  private sessionPromise: Promise<any> | null = null;
  private audioContext: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private inputScriptProcessor: ScriptProcessorNode | null = null;
  private mediaStream: MediaStream | null = null;
  private nextStartTime = 0;
  private videoInterval: number | null = null;
  private volumeInterval: number | null = null;
  private queuedSources: AudioBufferSourceNode[] = [];
  private connected = false;
  private config: AppConfig;
  // Tool calls Gemini cancelled (the person talked while a slow robot tool ran). Gemini ignores a cancelled
  // call's reply, so it's either carried by Gemini's repeat of the call (the robot answers a repeat with
  // the first call's reply) or, with no repeat, passed on as a note so Gemini still hears how it went.
  private cancelledCalls = new Set<string>();
  private callSeq = 0;
  private lastCallOf = new Map<string, number>();
  private lastSpokeAt = 0;  // when Gemini last sent speech (audio or text), ms
  // Pupper's move, chosen and waiting for Gemini to say it; then the app starts the stamp (SELF_STAMP_MARK).
  private autoFinish: { sentAt: number; timer: number; reply: string } | null = null;
  private autoFinishRunning = false;
  private stopCalls = 0;  // Gemini's stop calls (a stop during the app's stamp: its reply isn't passed on)
  private micQuietUntil = 0;  // Pupper's song is playing: the mic sends silence until then (SONG_MARK), ms
  private songTimer = 0;

  public robotBridge: RobotBridge;

  // Callbacks
  onLog: (entry: LogEntry) => void;
  onAudioLevel: (level: number) => void;
  onDisconnect: () => void;

  constructor(
    config: AppConfig,
    onLog: (entry: LogEntry) => void,
    onAudioLevel: (level: number) => void,
    onDisconnect: () => void
  ) {
    this.config = config;
    this.robotBridge = new RobotBridge(config.robotApiUrl);
    this.onLog = onLog;
    this.onAudioLevel = onAudioLevel;
    this.onDisconnect = onDisconnect;
    this.queuedSources = [];
  }

  async connect(apiKey: string, config: AppConfig, videoElement: HTMLVideoElement) {
    this.config = config;
    this.ai = new GoogleGenAI({ apiKey: apiKey });

    this.audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
    
    // Create Analyser for output audio to visualize speaker sound
    this.analyser = this.audioContext.createAnalyser();
    this.analyser.fftSize = 512;
    this.analyser.smoothingTimeConstant = 0.1;
    this.analyser.connect(this.audioContext.destination);

    this.startOutputVolumeMonitoring();

    const inputCtx = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      const tracks: MediaStreamTrack[] = [];

      // Try acquiring audio
      if (config.enableAudio) {
        try {
          const audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
            }
          });
          tracks.push(...audioStream.getAudioTracks());
          this.log('info', 'Microphone connected successfully');
        } catch (audioErr: any) {
          this.log('error', `Microphone access failed: ${audioErr.message || audioErr}`);
          console.warn('Microphone error:', audioErr);
        }
      }

      // Try acquiring video
      if (config.enableVideo && config.cameraSource === 'browser') {
        try {
          const videoStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 } }
          });
          tracks.push(...videoStream.getVideoTracks());
          this.log('info', 'Camera connected successfully');
        } catch (videoErr: any) {
          this.log('error', `Camera access failed: ${videoErr.message || videoErr}`);
          console.warn('Camera error:', videoErr);
        }
      }

      if (tracks.length > 0) {
        this.mediaStream = new MediaStream(tracks);
      }
    } else {
      this.log('error', 'MediaDevices API not available. Ensure you are on HTTPS or http://localhost');
      console.warn('MediaDevices API not available. Ensure you are on HTTPS or http://localhost');
    }

    if (config.enableVideo && config.cameraSource === 'browser' && videoElement && this.mediaStream && this.mediaStream.getVideoTracks().length > 0) {
      videoElement.srcObject = this.mediaStream;
      videoElement.play().catch(e => console.error("Video play failed", e));
    }

    const modelName = config.modelName === 'gemini-2.5-flash-native-audio-preview'
      ? 'gemini-2.5-flash-native-audio-preview-12-2025'
      : config.modelName;
    const isAudioOutput = isAudioOutputModel(modelName);

    // Ask the robot for Gemini's system prompt and tools (lab/prompt.md, the tools in lab/).
    const spec: any = await this.robotBridge.getTools();
    const robotTools: FunctionDeclaration[] = Array.isArray(spec?.tools) ? spec.tools : [];
    if (robotTools.length) {
      this.log('info', `Robot offers ${robotTools.length} tools: ${robotTools.map(t => t.name).join(', ')}`);
    } else {
      this.log('error', `Could not get tools from the robot (${spec?.message ?? 'no tools'}); Gemini can talk but not move.`);
    }
    let systemInstruction = [spec?.prompt, config.extraInstructions].filter(Boolean).join('\n\n');
    if (!isAudioOutput) {
      systemInstruction += '\n\nIMPORTANT: You do not have direct voice audio output. To speak out loud to the user or narrate your actions, you MUST invoke the "speak" function tool with your response text.';
    }

    const functionDeclarations = isAudioOutput ? robotTools : [...robotTools, SPEAK_TOOL];

    const liveConfig: any = {
      responseModalities: isAudioOutput ? [Modality.AUDIO] : [Modality.TEXT],
      systemInstruction: systemInstruction,
      tools: [{ functionDeclarations }],
      contextWindowCompression: { slidingWindow: {} },
    };

    if (isAudioOutput) {
      liveConfig.speechConfig = {
        voiceConfig: { prebuiltVoiceConfig: { voiceName: config.voiceName } },
      };
      // Gemini 3.1 Flash Live rejects these Gemini 2.5-only options during
      // session setup, which otherwise looks like a successful connection
      // followed immediately by an unexplained WebSocket close.
      const supportsExperimentalAudioFeatures = !modelName.toLowerCase().includes('gemini-3.1');
      if (supportsExperimentalAudioFeatures && config.enableAffectiveDialog) {
        liveConfig.enableAffectiveDialog = true;
      }
      if (supportsExperimentalAudioFeatures && config.enableProactiveAudio) {
        liveConfig.proactivity = { proactiveAudio: true };
      }
    }

    // Connect and store the promise
    this.log('info', `Connecting to ${modelName} (Audio Output: ${isAudioOutput ? 'Native' : 'Flash TTS via speak tool'})...`);
    this.sessionPromise = this.ai.live.connect({
      model: modelName,
      config: liveConfig,
      callbacks: {
        onopen: () => {
          this.connected = true;
          this.log('info', 'Session connected');
          if (this.mediaStream) {
            this.setupAudioInput(inputCtx, this.mediaStream);
          }
          if (config.enableVideo) {
            this.setupVideoInput(videoElement, config.cameraSource);
          }
        },
        onmessage: async (msg: LiveServerMessage) => {
          if (!this.connected) return;
          await this.handleMessage(msg);
        },
        onclose: (event: CloseEvent) => {
          const details = [
            event.code ? `code ${event.code}` : '',
            event.reason || '',
          ].filter(Boolean).join(': ');
          this.log('error', `Session closed${details ? ` (${details})` : ''}`);
          this.cleanup();
          this.onDisconnect();
        },
        onerror: (err: ErrorEvent) => {
          const details = err.message || err.error?.message || String(err.error || 'WebSocket error');
          this.log('error', `Session error: ${details}`);
          console.log(err);
        }
      }
    });

    // Wait for connection to ensure validity
    await this.sessionPromise;
  }

  private startOutputVolumeMonitoring() {
    if (this.volumeInterval) clearInterval(this.volumeInterval);
    this.volumeInterval = window.setInterval(() => {
      if (!this.analyser) return;
      
      const array = new Uint8Array(this.analyser.fftSize);
      this.analyser.getByteTimeDomainData(array);
      
      let sum = 0;
      for (let i = 0; i < array.length; i++) {
        const a = (array[i] - 128) / 128;
        sum += a * a;
      }
      const rms = Math.sqrt(sum / array.length);
      // Boost factor to make mouth movement more visible
      this.onAudioLevel(Math.min(1.0, rms * 3)); 
    }, 50);
  }

  private setupAudioInput(ctx: AudioContext, stream: MediaStream) {
    const source = ctx.createMediaStreamSource(stream);
    this.inputScriptProcessor = ctx.createScriptProcessor(4096, 1, 1);
    
    this.inputScriptProcessor.onaudioprocess = (e) => {
      if (!this.connected || !this.sessionPromise) return;

      const quiet = Date.now() < this.micQuietUntil;  // (Pupper's song: silence, not its lyrics)
      const inputData = quiet ? new Float32Array(e.inputBuffer.length) : e.inputBuffer.getChannelData(0);
      const pcmBlob = createPcmBlob(inputData);
      
      this.sessionPromise.then(session => {
        if (!this.connected) return;
        try {
           session.sendRealtimeInput({ 
             audio: { 
               data: pcmBlob.data, 
               mimeType: pcmBlob.mimeType 
             } 
           });
        } catch(err) {
           // Ignore errors if session is closing
        }
      });
    };

    source.connect(this.inputScriptProcessor);
    this.inputScriptProcessor.connect(ctx.destination);
  }

  private setupVideoInput(videoEl: HTMLVideoElement, source: 'browser' | 'server' | 'board') {
    if (this.videoInterval) clearInterval(this.videoInterval);
    
    if (source === 'browser') {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        
        this.videoInterval = window.setInterval(async () => {
          if (!this.connected || !this.sessionPromise || !ctx || !videoEl.videoWidth) return;
          
          canvas.width = videoEl.videoWidth * 0.5;
          canvas.height = videoEl.videoHeight * 0.5;
          ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
          
          canvas.toBlob(async (blob) => {
            if (!blob || !this.connected) return;
            const base64 = await blobToBase64(blob);
            this.sessionPromise?.then(session => {
                if (!this.connected) return;
                try {
                    session.sendRealtimeInput({ 
                      video: { 
                        mimeType: 'image/jpeg', 
                        data: base64 
                      }
                    })
                } catch(err) {}
            });
          }, 'image/jpeg', 0.6);
        }, 1000);
    } else {
        // Server source
        this.videoInterval = window.setInterval(async () => {
             if (!this.connected || !this.sessionPromise) return;
             const blob = await this.robotBridge.getCameraImage(source);
             if (blob && this.connected) {
                 const base64 = await blobToBase64(blob);
                 this.sessionPromise?.then(session => {
                    if (!this.connected) return;
                    try {
                        session.sendRealtimeInput({ 
                          video: { 
                            mimeType: 'image/jpeg', 
                            data: base64 
                          }
                        })
                    } catch(err) {}
                });
             }
        }, 1000); // 2Hz
    }
  }

  private async playAudioBase64(audioData: string): Promise<void> {
    if (!this.audioContext || !this.analyser) return;
    if (this.audioContext.state === 'suspended') {
      await this.audioContext.resume();
    }
    this.nextStartTime = Math.max(this.nextStartTime, this.audioContext.currentTime);
    const buffer = await decodeAudioData(audioData, this.audioContext);
    const source = this.audioContext.createBufferSource();
    source.buffer = buffer;
    source.connect(this.analyser);
    source.start(this.nextStartTime);
    this.queuedSources.push(source);
    this.nextStartTime += buffer.duration;

    // Streaming callers must be able to enqueue the next chunk immediately;
    // waiting for playback to finish here would recreate full-response latency.
    source.onended = () => {
      const idx = this.queuedSources.indexOf(source);
      if (idx !== -1) {
        this.queuedSources.splice(idx, 1);
      }
    };
  }

  private async synthesizeAndPlaySpeech(text: string): Promise<void> {
    try {
      if (!this.ai) return;
      const configuredModel = this.config.ttsModelName || "gemini-3.1-flash-tts-preview";
      const ttsModel = configuredModel === "gemini-2.5-flash-preview"
        ? "gemini-2.5-flash-preview-tts"
        : configuredModel;
      const supportsStreaming = ttsModel.startsWith("gemini-3.1-");
      this.log("info", "Synthesizing speech via " + ttsModel + (supportsStreaming ? " (streaming)..." : "..."));

      const request: any = {
        model: ttsModel,
        contents: [{ parts: [{ text }] }],
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {
                voiceName: this.config.voiceName || "Puck",
              }
            }
          }
        }
      };

      let receivedAudio = false;
      if (supportsStreaming) {
        const responseStream = await this.ai.models.generateContentStream(request);
        for await (const chunk of responseStream) {
          const parts = chunk.candidates?.[0]?.content?.parts || [];
          for (const part of parts) {
            const audioData = part.inlineData?.data;
            if (audioData) {
              receivedAudio = true;
              await this.playAudioBase64(audioData);
            }
          }
        }
      } else {
        const response = await this.ai.models.generateContent(request);
        const parts = response.candidates?.[0]?.content?.parts || [];
        for (const part of parts) {
          const audioData = part.inlineData?.data;
          if (audioData) {
            receivedAudio = true;
            await this.playAudioBase64(audioData);
          }
        }
      }

      if (!receivedAudio) {
        console.warn("No audio data returned by TTS model, using browser speech fallback");
        this.speakWithWebSpeech(text);
      }
    } catch (err: any) {
      this.log("error", "TTS error: " + (err.message || err) + ". Using browser speech fallback.");
      this.speakWithWebSpeech(text);
    }
  }

  private speakWithWebSpeech(text: string): void {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      let interval: number | null = null;
      utterance.onstart = () => {
        interval = window.setInterval(() => {
          this.onAudioLevel(0.2 + Math.random() * 0.3);
        }, 100);
      };
      const stopVisual = () => {
        if (interval) clearInterval(interval);
        this.onAudioLevel(0);
      };
      utterance.onend = stopVisual;
      utterance.onerror = stopVisual;
      window.speechSynthesis.speak(utterance);
    }
  }

  private async handleMessage(message: LiveServerMessage) {
    // Check for native audio output
    const audioData = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
    if (audioData) this.lastSpokeAt = Date.now();
    if (audioData && this.audioContext && this.analyser) {
      await this.playAudioBase64(audioData);
    }

    // Check for text output (useful for ER2 streaming / text models)
    const textPart = message.serverContent?.modelTurn?.parts?.find((p: any) => p.text)?.text;
    if (textPart) {
      this.lastSpokeAt = Date.now();
      this.log('model', `Text: ${textPart}`);
    }

    const cancelledIds = message.toolCallCancellation?.ids ?? [];
    if (cancelledIds.length) {
      cancelledIds.forEach(id => this.cancelledCalls.add(id));
      this.log('info', `Gemini cancelled tool call(s) ${cancelledIds.join(', ')} (the robot keeps going)`);
    }

    if (message.toolCall) {
      // All of one message's replies go back together: sent one at a time, Gemini answered each, and said
      // the same thing twice when it started a game (new_game and pupper_move in one message, 2026-12-02).
      const replies: { id?: string; name?: string; result: any; held?: boolean }[] = [];
      const seen = new Set<string>();
      for (const fc of message.toolCall.functionCalls ?? []) {
        const seq = ++this.callSeq;
        if (fc.name) this.lastCallOf.set(fc.name, seq);
        this.log('function', `Call: ${fc.name}(${JSON.stringify(fc.args)})`);
        let result: any = { success: true };
        if (fc.name === 'stop') this.stopCalls++;
        // The same game call twice in one message (new_game twice, 2026-12-02 18:27: the second was told "a game
        // is already going" and Gemini said that instead of its opening line): only the first one goes to the robot.
        const key = `${fc.name}:${JSON.stringify(Object.entries(fc.args ?? {}).sort())}`;
        const twice = GAME_TOOLS.includes(fc.name ?? '') && seen.has(key);
        seen.add(key);
        if (twice) this.log('info', `Gemini called ${fc.name} twice at once: only the first one goes to the robot`);
        const held = twice
          ? { success: true, message: `Same ${fc.name} call twice at once: this one did nothing. Act only on the other`
              + " one's reply, once." }
          : this.beforeCall(fc.name ?? '', replies);

        if (held) {
          result = held;
        } else try {
          // Helper args
          const args = fc.args as any;

          switch (fc.name) {
            case 'speak':
            case 'say':
            case 'narrate':
              if (isAudioOutputModel(this.config.modelName)) {
                result = { success: false, error: 'Native-audio models must speak through their Live API audio response' };
                break;
              }
              const speechText = args.text || args.message || args.content || '';
              if (speechText) {
                this.log('model', `Pupper: "${speechText}"`);
                await this.synthesizeAndPlaySpeech(speechText);
                result = { success: true, spoken: true, text: speechText };
              } else {
                result = { success: false, error: 'No text provided to speak' };
              }
              break;
            default:
              // Every other tool is defined and run on the robot (the tools in lab/).
              result = await this.robotBridge.callTool(fc.name, args ?? {});
          }
        } catch (e: any) {
          result = { error: e.message };
        }

        this.log(result?.success === false ? 'error' : 'function', `Result: ${fc.name} -> ${result?.message ?? JSON.stringify(result)}`);
        this.noticeSong(result);
        if (fc.id && this.cancelledCalls.has(fc.id)) {
          this.cancelledCalls.delete(fc.id);
          if (fc.name && this.lastCallOf.get(fc.name) !== seq) {
            this.log('info', `${fc.name} was cancelled; Gemini's repeat of it gets this reply`);
          } else if (this.connected && this.sessionPromise) {
            this.log('info', `${fc.name} was cancelled and not repeated: passing its reply on as a note`);
            const note = `[A note from Pupper's robot, not something the person said: don't answer it or mention it`
              + ` out loud.] Your ${fc.name} call was cut off when the person talked, but Pupper carried on and it has`
              + ` now finished. Its reply: ${JSON.stringify(result)}`;
            const chose = this.selfStampReply([{ name: fc.name, result }]);
            this.sessionPromise.then(session => {
              if (!this.connected) return;
              try {
                session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: note }] }], turnComplete: true });
                if (chose) this.armAutoFinish(String(chose.result.message));  // (its move: stamped once it's said)
              } catch (err) {
                // Session may have closed between check and send
              }
            });
          }
          continue;  // (Gemini ignores a reply to a call it cancelled)
        }
        replies.push({ id: fc.id, name: fc.name, result, held: !!held });
      }
      if (replies.length && this.connected && this.sessionPromise) {
        this.sessionPromise.then(session => {
          if (!this.connected) return;
          try {
            session.sendToolResponse({
              functionResponses: replies.map(r => ({ id: r.id, name: r.name, response: { result: r.result } })),
            });
            const last = replies[replies.length - 1];  // (an earlier reply's next call came in this same message)
            const chosen = this.selfStampReply(replies);
            if (chosen) this.armAutoFinish(String(chosen.result.message));
            const watched = chosen ?? last;
            this.watchGameReply(watched.name ?? '', watched.result);
          } catch (err) {
            // Session may have closed between check and send
          }
        });
      }
    }

    if (this.autoFinish && message.serverContent?.turnComplete && this.lastSpokeAt >= this.autoFinish.sentAt) {
      const playing = this.audioContext ? Math.max(0, this.nextStartTime - this.audioContext.currentTime) : 0;
      window.clearTimeout(this.autoFinish.timer);
      this.autoFinish.timer = window.setTimeout(() => this.runAutoFinish(), playing * 1000 + AFTER_LINE_MS);
    }
    if (this.autoFinish && message.serverContent?.interrupted) {  // (the person talked over it: hear them out)
      window.clearTimeout(this.autoFinish.timer);
      this.autoFinish.sentAt = Date.now();
      this.autoFinish.timer = window.setTimeout(() => this.runAutoFinish(), AUTO_FINISH_MAX_MS);
    }

    if (message.serverContent?.interrupted) {
      this.log('info', 'Model interrupted');
      this.queuedSources.forEach(s => {
        try { s.stop(); } catch (e) {}
      });
      this.queuedSources = [];
      this.nextStartTime = 0;
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    }
  }

  /** The reply (not one the app held back) that chose Pupper's move for it to stamp by itself, if any. */
  private selfStampReply(replies: { name?: string; result: any; held?: boolean }[]) {
    return replies.find(r => !r.held && SELF_STAMP_TOOLS.includes(r.name ?? '')
      && String(r.result?.message ?? '').includes(SELF_STAMP_MARK));
  }

  /** A reply that says Pupper's song is about to play: don't listen until it's over, then offer a rematch. */
  private noticeSong(result: any) {
    const m = SONG_MARK.exec(String(result?.message ?? ''));
    if (!m) return;
    const ms = (Number(m[1]) + Number(m[2])) * 1000 + 500;
    this.micQuietUntil = Date.now() + ms;
    this.log('info', `Pupper's song plays soon: not listening for ${Math.round(ms / 1000)} s`);
    window.clearTimeout(this.songTimer);
    this.songTimer = window.setTimeout(() => {
      this.micQuietUntil = 0;
      if (!this.connected || !this.sessionPromise) return;
      this.log('info', "Pupper's song is over: listening again");
      const message = "Pupper's song is over. Offer a rematch now, in one short line.";
      const note = `[A note from Pupper's robot, not something the person said: don't answer it or mention it out`
        + ` loud.] ${message}`;
      this.sessionPromise.then(session => {
        if (!this.connected) return;
        try {
          session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: note }] }], turnComplete: true });
          this.watchGameReply('finish_move', { message });
        } catch (err) {
          // Session may have closed between check and send
        }
      });
    }, ms);
  }

  private armAutoFinish(reply: string) {
    this.cancelAutoFinish();
    this.autoFinish = {
      sentAt: Date.now(), reply, timer: window.setTimeout(() => this.runAutoFinish(), AUTO_FINISH_MAX_MS),
    };
  }

  private cancelAutoFinish() {
    if (this.autoFinish) window.clearTimeout(this.autoFinish.timer);
    this.autoFinish = null;
  }

  /** A call from Gemini while Pupper's move waits to be said, or while the app has it stamping. */
  private beforeCall(name: string, earlier: { name?: string; result: any; held?: boolean }[] = []): any | null {
    if (name === 'finish_move' && this.autoFinishRunning) {
      return { success: true, message: "Pupper is already walking over to stamp your X. Don't call anything: when"
        + " it's down, Pupper's robot sends you a note, and that's when you say you've made your move." };
    }
    // A call in this same message has just chosen Pupper's move (new_game and pupper_move at once, 2026-12-02):
    // going ahead, Pupper would stamp before Gemini had said a word.
    const chosen = this.selfStampReply(earlier);
    if (chosen && (name === 'pupper_move' || name === 'finish_move')) {
      this.log('info', `Gemini called ${name} along with ${chosen.name}, which chose Pupper's move already: holding it`);
      return { success: true, message: `Nothing to do here: your ${chosen.name} reply has already chosen your move.`
        + " Say now just the line that reply gives you, once, then stop talking without calling anything." };
    }
    if (!this.autoFinish) return null;
    if (name === 'finish_move' || name === 'pupper_move') {
      if (this.lastSpokeAt < this.autoFinish.sentAt) {
        this.log('info', `Gemini called ${name} before saying its move: asking it to say the move first`);
        return { success: true, message: "Pupper hasn't moved yet, and your move is already chosen. Say now just the"
          + " line your last game reply gave you, once, then stop talking without calling anything: Pupper walks"
          + " over and stamps by itself once you've said it, and Pupper's robot sends you a note when the X is"
          + ` down. That reply: ${this.autoFinish.reply}` };
      }
      this.cancelAutoFinish();  // (it said its move, then called finish_move itself: that call stamps it)
      return null;
    }
    if (!['game_status', 'robot_status', 'look_at_board'].includes(name)) this.cancelAutoFinish();
    return null;
  }

  /** Pupper is walking over to stamp (the app's finish_move): a fun fact from the robot for Gemini to tell. */
  private async tellFunFact() {
    let fact: any;
    try {
      fact = await this.robotBridge.callTool('fun_fact', {});
    } catch (e) {
      return;
    }
    if (!fact?.success || !this.autoFinishRunning || !this.connected || !this.sessionPromise) return;
    this.log('info', `While Pupper walks over: ${fact.message}`);
    const note = `[A note from Pupper's robot, not something the person said: don't answer it or mention it out`
      + ` loud.] Pupper is walking over to stamp your X now. ${fact.message} Don't say you've made your move yet:`
      + ` Pupper's robot tells you when the X is down.`;
    this.sessionPromise.then(session => {
      if (!this.connected) return;
      try {
        session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: note }] }], turnComplete: true });
      } catch (err) {
        // Session may have closed between check and send
      }
    });
  }

  /** Gemini has said Pupper's move (or it's been AUTO_FINISH_MAX_MS): stamp it, then pass the reply on. */
  private async runAutoFinish() {
    if (!this.autoFinish || !this.connected) return;
    this.cancelAutoFinish();
    this.autoFinishRunning = true;
    const stopsAt = this.stopCalls;
    this.log('function', 'Call (by the app, now that Gemini has said its move): finish_move({})');
    let result: any;
    try {
      const stamped = this.robotBridge.callTool('finish_move', {});
      this.tellFunFact();  // (the walk over takes ~20 s: a fun fact meanwhile)
      result = await stamped;
    } catch (e: any) {
      result = { error: e.message };
    } finally {
      this.autoFinishRunning = false;
    }
    this.log(result?.success === false ? 'error' : 'function', `Result: finish_move -> ${result?.message ?? JSON.stringify(result)}`);
    this.noticeSong(result);
    if (!this.connected || !this.sessionPromise) return;
    if (this.stopCalls !== stopsAt) {
      this.log('info', "A stop came while Pupper was stamping: not passing finish_move's reply on");
      return;
    }
    const note = `[A note from Pupper's robot, not something the person said: don't answer it or mention it out`
      + ` loud.] Pupper's move is done. Its reply: ${result?.message ?? JSON.stringify(result)}`;
    this.sessionPromise.then(session => {
      if (!this.connected) return;
      try {
        session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: note }] }], turnComplete: true });
        this.watchGameReply('finish_move', result);
      } catch (err) {
        // Session may have closed between check and send
      }
    });
  }

  /**
   * A game tool's reply tells Gemini to call the next tool now, or to say a line now. It sometimes does
   * neither (2026-12-02: it ended its turn without calling finish_move, and once stayed quiet after
   * finish_move's "your turn" line), and the game stalls with Pupper silent. So if, a few seconds on, it
   * hasn't, remind it once, with the reply again.
   */
  private watchGameReply(name: string, result: any) {
    if (!['new_game', 'pupper_move', 'finish_move'].includes(name)) return;
    const message: string = typeof result?.message === 'string' ? result.message : '';
    // A call to make now: not one that waits for the person first ("ask them to draw theirs, then call ...").
    const wantsCall = /call (finish_move|pupper_move)/i.test(message)
      && !/(?<!never )\bask (the person|them)\b|help fix|when they|if you were/i.test(message);
    const wantsLine = /Say now|Celebrate|stalemate|Offer a rematch/i.test(message);
    if (!wantsCall && !wantsLine) return;
    const sentAt = Date.now();
    const seqAt = this.callSeq;
    const check = () => {
      if (!this.connected || !this.sessionPromise) return;
      const now = Date.now();
      let missing = '';
      if (wantsCall) {
        // Its line first, then the call: remind it only once it has gone quiet without calling (Gemini doesn't
        // talk while a call runs, so a reminder mid-line would cut it off).
        if (this.callSeq !== seqAt) return;
        const quiet = now - Math.max(sentAt, this.lastSpokeAt);
        if (now - sentAt < CALL_WATCH_MIN_MS || quiet < CALL_QUIET_MS) {
          if (now - sentAt < WATCH_MAX_MS) window.setTimeout(check, 500);
          return;
        }
        missing = 'make the tool call it names';
      } else {
        if (this.lastSpokeAt >= sentAt) return;
        if (now - sentAt < LINE_WATCH_MS) {
          window.setTimeout(check, 500);
          return;
        }
        missing = 'say its line out loud';
      }
      this.log('info', `Gemini hasn't acted on ${name}'s reply after ${Math.round((now - sentAt) / 1000)} s: reminding it to ${missing}`);
      const note = `[A note from Pupper's robot, not something the person said: don't answer it or mention it out`
        + ` loud.] You haven't done what your ${name} reply said yet: ${missing} now, talking only about the game.`
        + ` The reply: ${message}`;
      this.sessionPromise.then(session => {
        if (!this.connected) return;
        try {
          session.sendClientContent({ turns: [{ role: 'user', parts: [{ text: note }] }], turnComplete: true });
        } catch (err) {
          // Session may have closed between check and send
        }
      });
    };
    window.setTimeout(check, 1000);
  }

  /**
   * Stop all intervals and null out session/resources.
   * Called both on explicit disconnect and on server-side onclose.
   */
  private cleanup() {
    this.connected = false;
    this.cancelAutoFinish();
    window.clearTimeout(this.songTimer);
    this.micQuietUntil = 0;

    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }

    if (this.inputScriptProcessor) {
      this.inputScriptProcessor.disconnect();
      this.inputScriptProcessor = null;
    }
    if (this.videoInterval) {
      clearInterval(this.videoInterval);
      this.videoInterval = null;
    }
    if (this.volumeInterval) {
      clearInterval(this.volumeInterval);
      this.volumeInterval = null;
    }
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach(track => track.stop());
      this.mediaStream = null;
    }
    this.analyser = null;
    this.queuedSources = [];
    this.nextStartTime = 0;
  }

  public async disconnect() {
    // Set flag first to stop all in-flight sends immediately
    this.connected = false;
    this.cleanup();

    if (this.audioContext) {
      await this.audioContext.close();
      this.audioContext = null;
    }

    // Critical: Close the session to allow reconnection
    if (this.sessionPromise) {
      try {
        const session = await this.sessionPromise;
        await session.close();
      } catch (e) {
        console.error("Error closing session", e);
      }
    }

    this.sessionPromise = null;
    this.ai = null;
  }

  private log(type: LogEntry['type'], message: string) {
    this.onLog({
      id: Math.random().toString(36),
      timestamp: Date.now(),
      type,
      message
    });
  }
}
