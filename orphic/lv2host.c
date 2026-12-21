/* orphic-lv2host: run one LV2 plugin over a file, offline, for plugins lv2apply can't.
 *
 * lv2apply (lilv's tool) gives a plugin audio and control ports and nothing else, so a
 * plugin with an Atom port, or one that needs urid:map or a worker, won't run under it.
 * Guitarix's main amp (gx_amp) is one: it loads its tube and cabinet models on a worker.
 * This host gives it what it asks for, the simplest way that is correct offline:
 *
 *   - urid:map / unmap: a table of strings.
 *   - worker:schedule: the work runs at once, in the same thread, and its responses are
 *     delivered after the run() that asked for it, before the next one (offline, nothing
 *     is real-time, so waiting for the work is fine).
 *   - buf-size (bounded block length) and options: max/min block length and sample rate.
 *   - Atom input ports get an empty sequence each block; Atom outputs get a buffer and are
 *     ignored. CV ports get silence.
 *
 * Audio in and out are raw little-endian float32, interleaved, so Python writes them with
 * numpy and nothing else is needed.
 *
 *   orphic-lv2host URI IN.f32 OUT.f32 CHANNELS_IN RATE [-c SYMBOL VALUE]... [--preroll N]
 *                  [--midi EVENTS.txt] [--frames N]
 *
 * An instrument (amsynth, Helm): --midi gives a text file of MIDI events, one per line,
 * "FRAME STATUS DATA1 DATA2" (frames from the start of the output, after the preroll),
 * written into the plugin's MIDI input (the first Atom input that takes midi:MidiEvent)
 * in the block each falls in. With CHANNELS_IN 0 there's no audio in: IN.f32 is ignored
 * and --frames says how long the output is.
 *
 * --preroll N runs N frames of silence first (default one second) so a plugin that sets
 * itself up through its worker is ready before the audio starts. The output has exactly
 * as many frames as the input, with the plugin's own channel count (the caller divides
 * the file's size by the frames; plugins print to stdout, so it isn't used).
 */
#include <lilv/lilv.h>
#include <lv2/atom/atom.h>
#include <lv2/atom/util.h>
#include <lv2/buf-size/buf-size.h>
#include <lv2/core/lv2.h>
#include <lv2/midi/midi.h>
#include <lv2/options/options.h>
#include <lv2/urid/urid.h>
#include <lv2/worker/worker.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK 512
#define ATOM_CAP 8192

static char **uris = NULL;
static uint32_t n_uris = 0;

static LV2_URID map_uri(LV2_URID_Map_Handle h, const char *uri) {
    (void)h;
    for (uint32_t i = 0; i < n_uris; i++)
        if (!strcmp(uris[i], uri)) return i + 1;
    uris = realloc(uris, (n_uris + 1) * sizeof(char *));
    uris[n_uris] = strdup(uri);
    return ++n_uris;
}

static const char *unmap_uri(LV2_URID_Unmap_Handle h, LV2_URID urid) {
    (void)h;
    return (urid >= 1 && urid <= n_uris) ? uris[urid - 1] : NULL;
}

/* The worker, synchronous. Responses wait in a queue for after run(). */
typedef struct { uint32_t size; void *data; } Msg;
static Msg resp[256];
static int n_resp = 0;
static const LV2_Worker_Interface *worker = NULL;
static LV2_Handle handle = NULL;

static LV2_Worker_Status respond(LV2_Worker_Respond_Handle h, uint32_t size, const void *data) {
    (void)h;
    if (n_resp >= 256) return LV2_WORKER_ERR_NO_SPACE;
    resp[n_resp].size = size;
    resp[n_resp].data = malloc(size);
    memcpy(resp[n_resp].data, data, size);
    n_resp++;
    return LV2_WORKER_SUCCESS;
}

static LV2_Worker_Status schedule(LV2_Worker_Schedule_Handle h, uint32_t size, const void *data) {
    (void)h;
    if (!worker || !worker->work) return LV2_WORKER_ERR_UNKNOWN;
    if (getenv("ORPHIC_LV2_DEBUG")) fprintf(stderr, "orphic-lv2host: work scheduled (%u bytes)\n", size);
    return worker->work(handle, respond, NULL, size, data);
}

static void deliver(void) {
    for (int i = 0; i < n_resp; i++) {
        if (worker && worker->work_response) worker->work_response(handle, resp[i].size, resp[i].data);
        free(resp[i].data);
    }
    n_resp = 0;
    if (worker && worker->end_run) worker->end_run(handle);
}

static void die(const char *m) { fprintf(stderr, "orphic-lv2host: %s\n", m); exit(1); }

int main(int argc, char **argv) {
    if (argc < 6) die("usage: URI IN.f32 OUT.f32 CHANNELS_IN RATE [-c SYMBOL VALUE]... [--preroll N]");
    const char *uri_s = argv[1], *in_p = argv[2], *out_p = argv[3];
    int ch_in_file = atoi(argv[4]);
    double rate = atof(argv[5]);
    long preroll = (long)rate;
    const char *midi_p = NULL;
    long want_frames = -1;

    LilvWorld *world = lilv_world_new();
    lilv_world_load_all(world);
    LilvNode *uri = lilv_new_uri(world, uri_s);
    const LilvPlugin *plug = lilv_plugins_get_by_uri(lilv_world_get_all_plugins(world), uri);
    if (!plug) die("no such plugin");

    LilvNode *audio = lilv_new_uri(world, LV2_CORE__AudioPort);
    LilvNode *control = lilv_new_uri(world, LV2_CORE__ControlPort);
    LilvNode *atom = lilv_new_uri(world, LV2_ATOM__AtomPort);
    LilvNode *cv = lilv_new_uri(world, LV2_CORE__CVPort);
    LilvNode *input = lilv_new_uri(world, LV2_CORE__InputPort);
    LilvNode *midi_ev = lilv_new_uri(world, LV2_MIDI__MidiEvent);

    uint32_t np = lilv_plugin_get_num_ports(plug);
    float *values = calloc(np, sizeof(float));
    float *mins = calloc(np, sizeof(float)), *maxs = calloc(np, sizeof(float));
    lilv_plugin_get_port_ranges_float(plug, mins, maxs, values);
    for (uint32_t i = 0; i < np; i++)
        if (values[i] != values[i]) values[i] = (mins[i] == mins[i]) ? mins[i] : 0.0f;

    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--preroll") && i + 1 < argc) { preroll = atol(argv[++i]); continue; }
        if (!strcmp(argv[i], "--midi") && i + 1 < argc) { midi_p = argv[++i]; continue; }
        if (!strcmp(argv[i], "--frames") && i + 1 < argc) { want_frames = atol(argv[++i]); continue; }
        if (!strcmp(argv[i], "-c") && i + 2 < argc) {
            LilvNode *sym = lilv_new_string(world, argv[i + 1]);
            const LilvPort *p = lilv_plugin_get_port_by_symbol(plug, sym);
            lilv_node_free(sym);
            if (!p) { fprintf(stderr, "orphic-lv2host: no port %s\n", argv[i + 1]); return 1; }
            values[lilv_port_get_index(plug, p)] = (float)atof(argv[i + 2]);
            i += 2;
            continue;
        }
        die("bad argument");
    }

    /* Features. */
    LV2_URID_Map map = {NULL, map_uri};
    LV2_URID_Unmap unmap = {NULL, unmap_uri};
    LV2_Worker_Schedule sched = {NULL, schedule};
    int32_t block = BLOCK, minblock = 1;
    float srate = (float)rate;
    LV2_URID atom_Int = map_uri(NULL, LV2_ATOM__Int), atom_Float = map_uri(NULL, LV2_ATOM__Float);
    LV2_Options_Option opts[] = {
        {LV2_OPTIONS_INSTANCE, 0, map_uri(NULL, LV2_BUF_SIZE__maxBlockLength), sizeof(int32_t), atom_Int, &block},
        {LV2_OPTIONS_INSTANCE, 0, map_uri(NULL, LV2_BUF_SIZE__minBlockLength), sizeof(int32_t), atom_Int, &minblock},
        {LV2_OPTIONS_INSTANCE, 0, map_uri(NULL, LV2_BUF_SIZE__nominalBlockLength), sizeof(int32_t), atom_Int, &block},
        {LV2_OPTIONS_INSTANCE, 0, map_uri(NULL, "http://lv2plug.in/ns/ext/parameters#sampleRate"), sizeof(float), atom_Float, &srate},
        {LV2_OPTIONS_INSTANCE, 0, 0, 0, 0, NULL}};
    LV2_Feature f_map = {LV2_URID__map, &map}, f_unmap = {LV2_URID__unmap, &unmap};
    LV2_Feature f_sched = {LV2_WORKER__schedule, &sched}, f_opts = {LV2_OPTIONS__options, opts};
    LV2_Feature f_bounded = {LV2_BUF_SIZE__boundedBlockLength, NULL};
    LV2_Feature f_fixed = {LV2_BUF_SIZE__fixedBlockLength, NULL};
    LV2_Feature f_pow2 = {LV2_BUF_SIZE__powerOf2BlockLength, NULL};
    const LV2_Feature *features[] = {&f_map, &f_unmap, &f_sched, &f_opts, &f_bounded, &f_fixed, &f_pow2, NULL};

    LilvInstance *inst = lilv_plugin_instantiate(plug, rate, features);
    if (!inst) die("the plugin would not instantiate");
    handle = lilv_instance_get_handle(inst);
    worker = (const LV2_Worker_Interface *)lilv_instance_get_extension_data(inst, LV2_WORKER__interface);

    /* Ports. */
    int n_ain = 0, n_aout = 0;
    uint32_t ain[16], aout[16];
    float *abuf[64] = {0};
    LV2_Atom_Sequence *atoms[64] = {0};
    uint32_t atom_ix[64], n_atom = 0;
    int atom_is_in[64];
    LV2_URID seq_type = map_uri(NULL, LV2_ATOM__Sequence), chunk_type = map_uri(NULL, LV2_ATOM__Chunk);
    LV2_URID midi_type = map_uri(NULL, LV2_MIDI__MidiEvent);
    long midi_port = -1;
    for (uint32_t i = 0; i < np && i < 64; i++) {
        const LilvPort *p = lilv_plugin_get_port_by_index(plug, i);
        int is_in = lilv_port_is_a(plug, p, input);
        if (lilv_port_is_a(plug, p, audio) || lilv_port_is_a(plug, p, cv)) {
            abuf[i] = calloc(BLOCK, sizeof(float));
            lilv_instance_connect_port(inst, i, abuf[i]);
            if (lilv_port_is_a(plug, p, audio)) {
                if (is_in && n_ain < 16) ain[n_ain++] = i;
                else if (!is_in && n_aout < 16) aout[n_aout++] = i;
            }
        } else if (lilv_port_is_a(plug, p, control)) {
            lilv_instance_connect_port(inst, i, &values[i]);
        } else if (lilv_port_is_a(plug, p, atom)) {
            atoms[i] = calloc(1, ATOM_CAP);
            atom_ix[n_atom] = i;
            atom_is_in[n_atom++] = is_in;
            if (is_in && midi_port < 0 && lilv_port_supports_event(plug, p, midi_ev)) midi_port = i;
            lilv_instance_connect_port(inst, i, atoms[i]);
        } else {
            lilv_instance_connect_port(inst, i, NULL);
        }
    }
    if (!n_aout) die("the plugin has no audio out");
    if (!n_ain && !midi_p) die("the plugin takes no audio in; an instrument needs --midi");
    if (midi_p && midi_port < 0) die("--midi, but the plugin has no MIDI input");

    /* MIDI events, if any: frame, status, data1, data2. */
    long n_ev = 0, *ev_frame = NULL;
    uint8_t (*ev_msg)[3] = NULL;
    if (midi_p) {
        FILE *fm = fopen(midi_p, "r");
        if (!fm) die("can't read the MIDI events");
        long fr;
        unsigned b0, b1, b2;
        while (fscanf(fm, "%ld %u %u %u", &fr, &b0, &b1, &b2) == 4) {
            ev_frame = realloc(ev_frame, (n_ev + 1) * sizeof(long));
            ev_msg = realloc(ev_msg, (n_ev + 1) * sizeof(*ev_msg));
            ev_frame[n_ev] = fr;
            ev_msg[n_ev][0] = (uint8_t)b0; ev_msg[n_ev][1] = (uint8_t)b1; ev_msg[n_ev][2] = (uint8_t)b2;
            n_ev++;
        }
        fclose(fm);
    }

    long frames;
    float *in;
    if (ch_in_file > 0) {
        FILE *fi = fopen(in_p, "rb");
        if (!fi) die("can't read the input");
        fseek(fi, 0, SEEK_END);
        frames = ftell(fi) / (long)sizeof(float) / ch_in_file;
        fseek(fi, 0, SEEK_SET);
        in = malloc(sizeof(float) * frames * ch_in_file + 1);
        if (fread(in, sizeof(float), frames * ch_in_file, fi) != (size_t)(frames * ch_in_file)) die("short read");
        fclose(fi);
    } else {
        if (want_frames <= 0) die("with no audio in, say how long with --frames");
        frames = want_frames;
        in = NULL;
    }
    float *out = calloc(frames * n_aout + 1, sizeof(float));

    lilv_instance_activate(inst);
    long total = preroll + frames;
    for (long pos = 0; pos < total; pos += BLOCK) {
        uint32_t n = (uint32_t)((total - pos) < BLOCK ? (total - pos) : BLOCK);
        for (uint32_t a = 0; a < n_atom; a++) {
            LV2_Atom_Sequence *s = atoms[atom_ix[a]];
            if (atom_is_in[a]) {  /* an empty sequence, then any MIDI that falls in this block */
                s->atom.size = sizeof(LV2_Atom_Sequence_Body);
                s->atom.type = seq_type;
                s->body.unit = 0;
                s->body.pad = 0;
                if ((long)atom_ix[a] == midi_port)
                    for (long e = 0; e < n_ev; e++) {
                        long rel = ev_frame[e] + preroll - pos;
                        if (rel < 0 || rel >= (long)n) continue;
                        struct { LV2_Atom_Event ev; uint8_t msg[3]; } m;
                        m.ev.time.frames = rel;
                        m.ev.body.type = midi_type;
                        m.ev.body.size = 3;
                        memcpy(m.msg, ev_msg[e], 3);
                        if (!lv2_atom_sequence_append_event(s, ATOM_CAP - sizeof(LV2_Atom), &m.ev))
                            die("too many MIDI events in one block");
                    }
            } else {               /* room to write into */
                s->atom.size = ATOM_CAP - sizeof(LV2_Atom);
                s->atom.type = chunk_type;
            }
        }
        for (int c = 0; c < n_ain; c++)
            for (uint32_t k = 0; k < n; k++) {
                long f = pos + k - preroll;
                abuf[ain[c]][k] = (f < 0 || !in) ? 0.0f : in[f * ch_in_file + (c < ch_in_file ? c : 0)];
            }
        lilv_instance_run(inst, n);
        deliver();
        for (int c = 0; c < n_aout; c++)
            for (uint32_t k = 0; k < n; k++) {
                long f = pos + k - preroll;
                if (f >= 0) out[f * n_aout + c] = abuf[aout[c]][k];
            }
    }
    lilv_instance_deactivate(inst);

    FILE *fo = fopen(out_p, "wb");
    if (!fo) die("can't write the output");
    fwrite(out, sizeof(float), frames * n_aout, fo);
    fclose(fo);
    lilv_instance_free(inst);
    lilv_world_free(world);
    return 0;
}
