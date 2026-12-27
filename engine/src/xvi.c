/* xvi.c -- native Windows launcher for the two RX 9070 / 9070 XT models.
 *
 * Builds to xvi.exe next to the repository / release root.  No
 * PowerShell or Python is involved at run time: it resolves the model files,
 * prepares the ROCm user-space environment, launches ie-serve.exe hidden and
 * detached with logs in logs/, waits for /v1/models, and opens the web UI.
 *
 * Supported hardware is fixed: Radeon RX 9070 / RX 9070 XT (16 GiB, gfx1201).
 * Both default to 270336 total tokens (256K input + 8K room), Q4 KV and
 * optional DFlash when it fits. Short Qwen and legacy runs use RCO + Q8 KV.
 */
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <bcrypt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <ctype.h>
#include "xvi_vram.h"

#ifndef BCRYPT_SHA256_ALGORITHM
#define BCRYPT_SHA256_ALGORITHM L"SHA256"
#endif

#define XVI_VERSION "1.3.1"
#define DEFAULT_PORT 8090
#define DEFAULT_CTX 270336
#define QWEN_CHUNK 1024
#define MUSE_CHUNK 512
#define MAX_PATHW 4096

typedef struct {
  int model;                 /* 0 qwen, 1 muse, -1 unset */
  int port;
  int ctx, explicit_ctx;
  int chunk;                 /* 0 = model default */
  int draft;                 /* -1 auto/on, 0 off, 1 forced on */
  int noweb;
  int show_console;          /* --show-console: keep the server console visible (default hidden) */
  int restart;
  int action;                /* 0 start, 1 status, 2 stop, 3 help, 4 version, 5 fetch */
  int dry_run;
  int allow_vram_paging;
  const wchar_t *extra[128];
  int nextra;
} options;

typedef struct {
  DWORD pid;
  int model;
  int port;
  int ctx;
  int chunk;
  int draft;
  int kv; /* 0: Q8, 1: Q4 */
  int valid, resident;
} server_state;

static options g_opt;
static wchar_t g_root[MAX_PATHW];
static wchar_t g_engine[MAX_PATHW];
static wchar_t g_build[MAX_PATHW];
static wchar_t g_models[MAX_PATHW];
static wchar_t g_logs[MAX_PATHW];
static wchar_t g_serve[MAX_PATHW];
static wchar_t g_hsaco[MAX_PATHW];
static int g_kv_q4;
static wchar_t g_saluki[MAX_PATHW];
static wchar_t g_webui[MAX_PATHW];
static wchar_t g_envbin[MAX_PATHW];

static void utf8(const wchar_t *w, char *out, size_t cap) {
  if (!cap) return;
  if (!w || !*w) { out[0] = 0; return; }
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL);
  if (n <= 0) out[0] = 0;
}

static void wcopy(wchar_t *dst, size_t cap, const wchar_t *src) {
  if (!cap) return;
  if (!src) { dst[0] = 0; return; }
  wcsncpy(dst, src, cap - 1);
  dst[cap - 1] = 0;
}

static void wjoin(wchar_t *out, size_t cap, const wchar_t *a, const wchar_t *b) {
  size_t n = wcslen(a);
  if (n && (a[n - 1] == L'\\' || a[n - 1] == L'/')) {
    _snwprintf(out, cap, L"%ls%ls", a, b);
  } else {
    _snwprintf(out, cap, L"%ls\\%ls", a, b);
  }
  out[cap - 1] = 0;
}

static int is_file(const wchar_t *path) {
  DWORD a = GetFileAttributesW(path);
  return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static int is_dir(const wchar_t *path) {
  DWORD a = GetFileAttributesW(path);
  return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

static void mkdirs(const wchar_t *path) {
  wchar_t tmp[MAX_PATHW];
  wcopy(tmp, MAX_PATHW, path);
  for (wchar_t *p = tmp; *p; p++) {
    if (*p == L'/' ) *p = L'\\';
    if (*p == L'\\' && p != tmp && p[-1] != L':') {
      *p = 0;
      if (*tmp) CreateDirectoryW(tmp, NULL);
      *p = L'\\';
    }
  }
  CreateDirectoryW(tmp, NULL);
}

static int path_is(const wchar_t *a, const wchar_t *b) {
  return _wcsicmp(a, b) == 0;
}

static void prepend_path(const wchar_t *dir) {
  if (!dir || !*dir) return;
  DWORD need = GetEnvironmentVariableW(L"PATH", NULL, 0);
  size_t cap = (size_t)(need ? need : 1) + wcslen(dir) + 4;
  wchar_t *old = (wchar_t *)calloc(cap, sizeof(wchar_t));
  if (!old) return;
  DWORD got = GetEnvironmentVariableW(L"PATH", old, (DWORD)cap);
  if (!got) old[0] = 0;
  const wchar_t *p = old;
  while (*p) {
    const wchar_t *e = wcschr(p, L';');
    size_t n = e ? (size_t)(e - p) : wcslen(p);
    if (n == wcslen(dir) && _wcsnicmp(p, dir, n) == 0) { free(old); return; }
    p = e ? e + 1 : p + n;
  }
  size_t ncap = wcslen(dir) + 1 + wcslen(old) + 1;
  wchar_t *nw = (wchar_t *)calloc(ncap, sizeof(wchar_t));
  if (!nw) { free(old); return; }
  _snwprintf(nw, ncap, L"%ls;%ls", dir, old);
  SetEnvironmentVariableW(L"PATH", nw);
  free(nw);
  free(old);
}

static int env_has(const wchar_t *name) {
  DWORD n = GetEnvironmentVariableW(name, NULL, 0);
  if (n == 0) {
    DWORD e = GetLastError();
    return e != ERROR_ENVVAR_NOT_FOUND;
  }
  return 1;
}

static int env_on(const wchar_t *name) {
  wchar_t v[16];
  DWORD n = GetEnvironmentVariableW(name, v, 16);
  if (!n || n >= 16) return 0;
  return v[0] == L'1' || v[0] == L't' || v[0] == L'T' || v[0] == L'y' || v[0] == L'Y';
}

static void env_default(const wchar_t *name, const wchar_t *value) {
  if (!env_has(name)) SetEnvironmentVariableW(name, value);
}

static void env_force(const wchar_t *name, const wchar_t *value) {
  SetEnvironmentVariableW(name, value);
}

static void env_default_a(const wchar_t *name, const char *value) {
  if (!env_has(name)) {
    wchar_t w[1024];
    MultiByteToWideChar(CP_UTF8, 0, value, -1, w, 1024);
    SetEnvironmentVariableW(name, w);
  }
}

static void env_force_a(const wchar_t *name, const char *value) {
  wchar_t w[1024];
  MultiByteToWideChar(CP_UTF8, 0, value, -1, w, 1024);
  SetEnvironmentVariableW(name, w);
}

static int parse_int(const wchar_t *s, int *out) {
  if (!s || !*s) return 0;
  wchar_t *end = NULL;
  long v = wcstol(s, &end, 10);
  if (!end || *end) return 0;
  if (v < 0 || v > 1048576) return 0;
  *out = (int)v;
  return 1;
}

static void print_usage(void) {
  puts("xvi " XVI_VERSION "  -  Qwen4 35B A3B / Muse Glimmer 1.5 on RX 9070 / 9070 XT (16 GiB)");
  puts("");
  puts("Usage: xvi.exe [--qwen | --muse] [options]");
  puts("");
  puts("  --qwen, --muse       Select the model. If neither is given, asks interactively.");
  puts("  --nowebui            Do not open the browser automatically (server UI still available).");
  puts("  --show-console       Keep the server console window visible (default: hidden; logs in logs/).");
  puts("  --no-draft           Disable DFlash (auto-selected to fit VRAM by default).");
  puts("  --allow-vram-paging  Use legacy context and host staging without residency checks.");
  puts("  --port N             Local server port (default 8090).");
  puts("  --ctx N              Exact context (default 270336, including 8192 output tokens).");
  puts("  --chunk N            Exact prefill chunk (automatic by default).");
  puts("  --restart            Restart the managed server even if it is already running.");
  puts("  --status             Print the active server on this port.");
  puts("  --stop               Stop the managed server on this port.");
  puts("  --fetch              Download/verify model files with curl (both models, or add --qwen / --muse).");
  puts("  --dry-run            Print the server command without launching it.");
  puts("  --help               Show this help.");
  puts("  --version            Show version.");
  puts("");
  puts("Unrecognized arguments beginning with -- are passed through to ie-serve.exe.");
  puts("Both use Q4 KV at 256K. Qwen4 --ctx 65536 or smaller uses RCO and Q8 KV. Vision loads automatically.");
  puts("Qwen4 launcher defaults: reasoning cap 16,384 tokens and loop penalty 1.05");
  puts("(override with --reasoning-budget N and --dry-multiplier M).");
  puts("Vision and tool calling work on both models. Logs: logs\\xvi-<port>.log");
}

static void print_state_status(const server_state *st, const char *http_body, DWORD pid) {
  char id[128] = "";
  unsigned ctx = 0, chunk = 0, draft = 0;
  if (http_body) {
    const char *p = strstr(http_body, "\"id\":\"");
    if (p) {
      p += 6;
      size_t n = 0;
      while (*p && *p != '"' && n + 1 < sizeof id) id[n++] = *p++;
      id[n] = 0;
    }
    const char *c = strstr(http_body, "\"context_length\":");
    if (c) ctx = (unsigned)strtoul(c + 17, NULL, 10);
    const char *k = strstr(http_body, "\"chunk_size\":");
    if (k) chunk = (unsigned)strtoul(k + 13, NULL, 10);
    const char *d = strstr(http_body, "\"draft_tokens\":");
    if (d) draft = (unsigned)strtoul(d + 15, NULL, 10);
  }
  if (!id[0] && st && st->valid) {
    snprintf(id, sizeof id, "%s", st->model == 0 ? "qwen4-35b-a3b" : "muse-glimmer-1.5-30b");
  }
  if (!ctx && st && st->valid) ctx = (unsigned)st->ctx;
  if (!chunk && st && st->valid) chunk = (unsigned)st->chunk;
  if (!draft && st && st->valid) draft = st->draft ? 7 : 0;
  if (!id[0]) { puts("xvi is not running on this port."); return; }
  char label[96];
  if (strstr(id, "qwen")) snprintf(label, sizeof label, "qwen4-35b-a3b");
  else snprintf(label, sizeof label, "muse-glimmer-1.5-30b");
  printf("xvi  %s  |  %u context  |  ", label, ctx);
  if (draft) printf("DFlash2 (%u)\n", draft); else puts("direct decode");
  printf("Chat  http://127.0.0.1:%d/    API  http://127.0.0.1:%d/v1", g_opt.port, g_opt.port);
  if (pid) printf("    PID %lu", (unsigned long)pid);
  putchar('\n');
  const int kv4 = st && st->valid ? st->kv : (strstr(id, "qwen") ? 0 : 1);
  printf("Chunk %u  |  %s KV  |  %s\n", chunk, kv4 ? "Q4" : "Q8", ctx == DEFAULT_CTX ? "256K profile" : "custom context");
}

/* ---- HTTP loopback client ------------------------------------------------ */

static int http_get(int port, const char *path, char *body, size_t bodycap, int *http_status) {
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == INVALID_SOCKET) return 0;
  DWORD to = 1500;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to, sizeof to);
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to, sizeof to);
  struct sockaddr_in a;
  memset(&a, 0, sizeof a);
  a.sin_family = AF_INET;
  a.sin_port = htons((u_short)port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(s, (struct sockaddr *)&a, sizeof a) != 0) { closesocket(s); return 0; }
  char req[512];
  int rn = snprintf(req, sizeof req, "GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", path);
  if (send(s, req, rn, 0) <= 0) { closesocket(s); return 0; }
  char buf[16384];
  int total = 0;
  for (;;) {
    int n = recv(s, buf + total, (int)(sizeof buf - 1 - (size_t)total), 0);
    if (n <= 0) break;
    total += n;
    if ((size_t)total >= sizeof buf - 1) break;
  }
  closesocket(s);
  buf[total] = 0;
  if (total < 12 || strncmp(buf, "HTTP/1.", 7) != 0) return 0;
  const char *sp = strchr(buf, ' ');
  int status = sp ? atoi(sp + 1) : 0;
  if (http_status) *http_status = status;
  const char *b = strstr(buf, "\r\n\r\n");
  if (!b) b = strstr(buf, "\n\n");
  if (b) b += (b[0] == '\r') ? 4 : 2; else b = "";
  if (body && bodycap) {
    strncpy(body, b, bodycap - 1);
    body[bodycap - 1] = 0;
  }
  return 1;
}

static int print_residency(int port) {
  char body[2048];
  int code;
  if (!http_get(port, "/stats", body, sizeof body, &code) || code != 200) return 1;
  const char *p = strstr(body, "\"vram\":{");
  if (!p) return 1;
  if (strstr(p, "\"guard\":false")) {
    puts("VRAM guard off");
    return 1;
  }
  const char *lo = strstr(p, "\"local_bytes\":"), *bu = strstr(p, "\"budget_bytes\":");
  const char *ded = strstr(p, "\"dedicated_bytes\":");
  if (lo && bu) {
    printf("VRAM  %.2f GiB local  |  %.2f GiB budget",
           strtoull(lo + strlen("\"local_bytes\":"), NULL, 10) / 1073741824.0,
           strtoull(bu + strlen("\"budget_bytes\":"), NULL, 10) / 1073741824.0);
    if (ded) printf("  |  %.2f GiB dedicated", strtoull(ded + strlen("\"dedicated_bytes\":"), NULL, 10) / 1073741824.0);
    puts("  |  guard on");
  }
  if (!strstr(p, "\"fits\":false")) return 1;
  fputs("xvi: VRAM pressure. Free GPU memory and retry. Use --restart if still blocked.\n", stderr);
  return 0;
}

static int fetch_models(int port, char *body, size_t cap, DWORD timeout_ms) {
  ULONGLONG t0 = GetTickCount64();
  for (;;) {
    int st = 0;
    if (http_get(port, "/v1/models", body, cap, &st) && st == 200) return 1;
    if (GetTickCount64() - t0 >= timeout_ms) return 0;
    Sleep(250);
  }
}

/* ---- paths, state and process helpers ------------------------------------ */

static int resolve_root(const wchar_t *exe_path) {
  wchar_t dir[MAX_PATHW];
  wcopy(dir, MAX_PATHW, exe_path);
  wchar_t *sl = wcsrchr(dir, L'\\');
  if (!sl) sl = wcsrchr(dir, L'/');
  if (sl) *sl = 0; else dir[0] = 0;
  wchar_t cand[MAX_PATHW];
  wchar_t test[MAX_PATHW];
  for (int up = 0; up < 4; up++) {
    wcopy(cand, MAX_PATHW, dir);
    wjoin(test, MAX_PATHW, cand, L"engine\\build\\ie-serve.exe");
    if (is_file(test)) {
      wcopy(g_root, MAX_PATHW, cand);
      wjoin(g_engine, MAX_PATHW, g_root, L"engine");
      wjoin(g_build, MAX_PATHW, g_engine, L"build");
      wjoin(g_serve, MAX_PATHW, g_build, L"ie-serve.exe");
      wjoin(g_hsaco, MAX_PATHW, g_build, L"ie_kernels_q8.hsaco");
      wjoin(g_saluki, MAX_PATHW, g_build, L"ie_saluki_kernels.hsaco");
      wjoin(g_webui, MAX_PATHW, g_engine, L"web\\index.html");
      wjoin(g_models, MAX_PATHW, g_root, L"models");
      wjoin(g_logs, MAX_PATHW, g_root, L"logs");
      wjoin(g_envbin, MAX_PATHW, g_root, L"runtime");
      return 1;
    }
    wchar_t *p = wcsrchr(dir, L'\\');
    if (!p) break;
    *p = 0;
  }
  return 0;
}

static void state_path(int port, wchar_t *out, size_t cap) {
  wchar_t name[64];
  _snwprintf(name, 64, L"xvi-%d.state", port);
  wjoin(out, cap, g_logs, name);
}

static int read_state(int port, server_state *st) {
  memset(st, 0, sizeof *st);
  wchar_t path[MAX_PATHW];
  state_path(port, path, MAX_PATHW);
  HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE) return 0;
  char buf[1024];
  DWORD got = 0;
  ReadFile(h, buf, sizeof buf - 1, &got, NULL);
  CloseHandle(h);
  buf[got] = 0;
  char *line = buf;
  while (line && *line) {
    char *nl = strchr(line, '\n');
    if (nl) *nl = 0;
    if (!strncmp(line, "pid=", 4)) st->pid = (DWORD)strtoul(line + 4, NULL, 10);
    else if (!strncmp(line, "model=", 6)) st->model = !strcmp(line + 6, "qwen") ? 0 : 1;
    else if (!strncmp(line, "port=", 5)) st->port = atoi(line + 5);
    else if (!strncmp(line, "ctx=", 4)) st->ctx = atoi(line + 4);
    else if (!strncmp(line, "chunk=", 6)) st->chunk = atoi(line + 6);
    else if (!strncmp(line, "draft=", 6)) st->draft = atoi(line + 6);
    else if (!strncmp(line, "kv=", 3)) st->kv = atoi(line + 3);
    else if (!strncmp(line, "resident=", 9)) st->resident = atoi(line + 9);
    line = nl ? nl + 1 : NULL;
  }
  st->valid = st->pid != 0;
  return st->valid;
}

static void write_state(const server_state *st) {
  mkdirs(g_logs);
  wchar_t path[MAX_PATHW];
  state_path(st->port, path, MAX_PATHW);
  char buf[512];
  int n = snprintf(buf, sizeof buf, "pid=%lu\nmodel=%s\nport=%d\nctx=%d\nchunk=%d\ndraft=%d\nkv=%d\nresident=%d\n",
                   (unsigned long)st->pid, st->model == 0 ? "qwen" : "muse", st->port, st->ctx, st->chunk, st->draft, st->kv, st->resident);
  HANDLE h = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE) return;
  DWORD wr = 0;
  WriteFile(h, buf, (DWORD)n, &wr, NULL);
  CloseHandle(h);
}

static void clear_state(int port) {
  wchar_t path[MAX_PATHW];
  state_path(port, path, MAX_PATHW);
  DeleteFileW(path);
}

static int process_is_our_server(DWORD pid) {
  if (!pid) return 0;
  HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
  if (!h) return 0;
  DWORD code = 0;
  if (GetExitCodeProcess(h, &code) && code != STILL_ACTIVE) { CloseHandle(h); return 0; }
  wchar_t img[MAX_PATHW];
  DWORD sz = MAX_PATHW;
  int ok = QueryFullProcessImageNameW(h, 0, img, &sz) && path_is(img, g_serve);
  CloseHandle(h);
  return ok;
}

static int stop_pid(DWORD pid, int model, int verbose) {
  HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
  if (!h) return 0;
  wchar_t img[MAX_PATHW];
  DWORD sz = MAX_PATHW;
  int ours = QueryFullProcessImageNameW(h, 0, img, &sz) && path_is(img, g_serve);
  if (!ours) { CloseHandle(h); return 0; }
  TerminateProcess(h, 0);
  WaitForSingleObject(h, 15000);
  CloseHandle(h);
  if (verbose) printf("Unloaded %s on port %d.\n", model == 0 ? "qwen" : "muse", g_opt.port);
  return 1;
}

static int running_state(int port, server_state *st) {
  if (!read_state(port, st)) return 0;
  if (!process_is_our_server(st->pid)) { clear_state(port); st->valid = 0; return 0; }
  return 1;
}

/* Read the newest "load NN.N% |bar| phase" line from the server log while it loads. The server prints these
 * to stderr before it starts listening, so the launcher uses the log file for the live loading bar. */
static int read_load_progress(const wchar_t *path, char *phase, size_t cap, double *pct) {
  HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE) return 0;
  LARGE_INTEGER sz;
  memset(&sz, 0, sizeof sz);
  if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0) { CloseHandle(h); return 0; }
  const long long keep = 4096;
  LARGE_INTEGER off;
  off.QuadPart = sz.QuadPart > keep ? sz.QuadPart - keep : 0;
  SetFilePointerEx(h, off, NULL, FILE_BEGIN);
  char buf[4097];
  DWORD got = 0;
  ReadFile(h, buf, (DWORD)(sz.QuadPart - off.QuadPart), &got, NULL);
  CloseHandle(h);
  buf[got] = 0;
  const char *last = NULL;
  for (const char *p = buf; (p = strstr(p, "load ")) != NULL; p += 5) last = p;
  if (!last) return 0;
  const char *q = last + 5;
  char *end = NULL;
  double v = strtod(q, &end);
  if (end == q || *end != '%') return 0;
  const char *b1 = strchr(q, '|');
  if (!b1) return 0;
  const char *b2 = strchr(b1 + 1, '|');
  if (!b2) return 0;
  q = b2 + 1;
  while (*q == ' ') q++;
  size_t n = 0;
  while (*q && *q != '\r' && *q != '\n' && n + 1 < cap) phase[n++] = *q++;
  while (n > 0 && phase[n - 1] == ' ') n--;
  phase[n] = 0;
  *pct = v;
  return n > 0;
}

static void print_log_tail(int port, int lines) {
  wchar_t name[64], path[MAX_PATHW];
  _snwprintf(name, 64, L"xvi-%d.log", port);
  wjoin(path, MAX_PATHW, g_logs, name);
  HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE) return;
  LARGE_INTEGER sz;
  if (GetFileSizeEx(h, &sz) && sz.QuadPart > 0) {
    long long keep = 16384;
    LARGE_INTEGER off;
    off.QuadPart = sz.QuadPart > keep ? sz.QuadPart - keep : 0;
    SetFilePointerEx(h, off, NULL, FILE_BEGIN);
    char *buf = (char *)malloc((size_t)(sz.QuadPart - off.QuadPart) + 1);
    if (buf) {
      DWORD got = 0;
      ReadFile(h, buf, (DWORD)(sz.QuadPart - off.QuadPart), &got, NULL);
      buf[got] = 0;
      int n = 0;
      char *p = buf;
      while (*p) {
        if (*p == '\n') n++;
        p++;
      }
      int skip = n > lines ? n - lines : 0;
      p = buf;
      while (skip > 0 && *p) { if (*p++ == '\n') skip--; }
      fputs(p, stderr);
      free(buf);
    }
  }
  CloseHandle(h);
}

/* ---- Win32 process command lines ---------------------------------------- */

typedef struct { wchar_t *p; size_t n, cap; } wbuf;

static void wb_init(wbuf *b) { b->p = NULL; b->n = 0; b->cap = 0; }
static void wb_need(wbuf *b, size_t extra) {
  if (b->n + extra + 1 <= b->cap) return;
  size_t nc = b->cap ? b->cap * 2 : 1024;
  while (nc < b->n + extra + 1) nc *= 2;
  wchar_t *np = (wchar_t *)realloc(b->p, nc * sizeof(wchar_t));
  if (!np) exit(1);
  b->p = np;
  b->cap = nc;
}
static void wb_puts(wbuf *b, const wchar_t *s) {
  size_t l = wcslen(s);
  wb_need(b, l);
  memcpy(b->p + b->n, s, l * sizeof(wchar_t));
  b->n += l;
  b->p[b->n] = 0;
}
static void wb_putc(wbuf *b, wchar_t c) {
  wb_need(b, 1);
  b->p[b->n++] = c;
  b->p[b->n] = 0;
}
static void wb_arg(wbuf *b, const wchar_t *arg) {
  int quote = !*arg || wcspbrk(arg, L" \t\"") != NULL;
  if (!quote) { wb_puts(b, arg); return; }
  wb_putc(b, L'"');
  size_t back = 0;
  for (const wchar_t *p = arg; *p; p++) {
    if (*p == L'\\') { back++; continue; }
    if (*p == L'"') {
      for (size_t i = 0; i < back * 2 + 1; i++) wb_putc(b, L'\\');
      wb_putc(b, L'"');
      back = 0;
      continue;
    }
    while (back) { wb_putc(b, L'\\'); back--; }
    wb_putc(b, *p);
  }
  while (back) { wb_putc(b, L'\\'); back--; }
  wb_putc(b, L'"');
}

static void add_arg(wbuf *b, const wchar_t *s) {
  wb_putc(b, L' ');
  wb_arg(b, s);
}

static void add_arg_a(wbuf *b, const char *s) {
  wchar_t w[1024];
  MultiByteToWideChar(CP_UTF8, 0, s, -1, w, 1024);
  add_arg(b, w);
}

static int spawn_capture(const wchar_t *exe, const wchar_t *cmdline, const wchar_t *cwd,
                         const wchar_t *stdout_path, int hidden, int inherit_console, int wait, DWORD *pid_out) {
  SECURITY_ATTRIBUTES sa;
  memset(&sa, 0, sizeof sa);
  sa.nLength = sizeof sa;
  sa.bInheritHandle = TRUE;
  HANDLE hout = INVALID_HANDLE_VALUE, herr = INVALID_HANDLE_VALUE, hin = INVALID_HANDLE_VALUE;
  if (stdout_path) {
    hout = CreateFileW(stdout_path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hout == INVALID_HANDLE_VALUE) return 0;
    herr = hout;
  } else if (inherit_console) {
    hout = GetStdHandle(STD_OUTPUT_HANDLE);
    herr = GetStdHandle(STD_ERROR_HANDLE);
    hin = GetStdHandle(STD_INPUT_HANDLE);
  } else {
    hin = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    hout = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    herr = hout;
  }
  STARTUPINFOW si;
  memset(&si, 0, sizeof si);
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
  si.wShowWindow = hidden ? SW_HIDE : SW_SHOW;
  si.hStdInput = hin;
  si.hStdOutput = hout;
  si.hStdError = herr;
  PROCESS_INFORMATION pi;
  memset(&pi, 0, sizeof pi);
  wchar_t *cmdbuf = (wchar_t *)malloc((wcslen(cmdline) + 1) * sizeof(wchar_t));
  if (!cmdbuf) return 0;
  wcscpy(cmdbuf, cmdline);
  DWORD flags = hidden ? CREATE_NO_WINDOW : 0;
  BOOL ok = CreateProcessW(exe, cmdbuf, NULL, NULL, TRUE, flags, NULL, cwd, &si, &pi);
  free(cmdbuf);
  if (hout != INVALID_HANDLE_VALUE && stdout_path) CloseHandle(hout);
  if (hin != INVALID_HANDLE_VALUE && !inherit_console) CloseHandle(hin);
  if (!ok) return 0;
  if (pid_out) *pid_out = pi.dwProcessId;
  if (wait < 0) WaitForSingleObject(pi.hProcess, INFINITE);
  else if (wait > 0) WaitForSingleObject(pi.hProcess, (DWORD)wait);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return 1;
}

/* ---- SHA-256 + fetch ----------------------------------------------------- */

static int sha256_file(const wchar_t *path, char out_hex[65]) {
  HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (f == INVALID_HANDLE_VALUE) return 0;
  BCRYPT_ALG_HANDLE alg = NULL;
  BCRYPT_HASH_HANDLE hash = NULL;
  DWORD objlen = 0, got = 0, hlen = 0;
  int ok = 0;
  unsigned char *obj = NULL;
  unsigned char digest[32];
  unsigned char *buf = (unsigned char *)malloc(1 << 20);
  if (!buf) { CloseHandle(f); return 0; }
  if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, NULL, 0) >= 0 &&
      BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, (PUCHAR)&objlen, sizeof objlen, &got, 0) >= 0 &&
      (obj = (unsigned char *)malloc(objlen)) != NULL &&
      BCryptGetProperty(alg, BCRYPT_HASH_LENGTH, (PUCHAR)&hlen, sizeof hlen, &got, 0) >= 0 &&
      BCryptCreateHash(alg, &hash, obj, objlen, NULL, 0, 0) >= 0) {
    ok = 1;
    for (;;) {
      DWORD n = 0;
      if (!ReadFile(f, buf, 1 << 20, &n, NULL)) { ok = 0; break; }
      if (!n) break;
      if (BCryptHashData(hash, buf, n, 0) < 0) { ok = 0; break; }
    }
    if (ok && BCryptFinishHash(hash, digest, 32, 0) < 0) ok = 0;
  }
  if (hash) BCryptDestroyHash(hash);
  if (alg) BCryptCloseAlgorithmProvider(alg, 0);
  free(obj);
  free(buf);
  CloseHandle(f);
  if (!ok) return 0;
  static const char hex[] = "0123456789abcdef";
  for (int i = 0; i < 32; i++) { out_hex[i * 2] = hex[digest[i] >> 4]; out_hex[i * 2 + 1] = hex[digest[i] & 15]; }
  out_hex[64] = 0;
  return 1;
}

static int file_size_u64(const wchar_t *path, uint64_t *out) {
  WIN32_FILE_ATTRIBUTE_DATA a;
  if (!GetFileAttributesExW(path, GetFileExInfoStandard, &a)) return 0;
  *out = ((uint64_t)a.nFileSizeHigh << 32) | a.nFileSizeLow;
  return 1;
}

static int verify_file(const wchar_t *path, uint64_t want_size, const char *want_sha) {
  uint64_t sz = 0;
  if (!file_size_u64(path, &sz)) return 0;
  if (sz != want_size) return 0;
  char *sha = (char *)malloc(65);
  if (!sha) return 0;
  int ok = sha256_file(path, sha) && !strcmp(sha, want_sha);
  free(sha);
  return ok;
}

static void fetch_one(const wchar_t *dir, const char *name_a, const wchar_t *name_w, uint64_t size, const char *sha,
                      const wchar_t *url) {
  wchar_t finalpath[MAX_PATHW], part[MAX_PATHW];
  wjoin(finalpath, MAX_PATHW, dir, name_w);
  if (is_file(finalpath)) {
    printf("Checking %s ... ", name_a);
    fflush(stdout);
    if (!verify_file(finalpath, size, sha)) { printf("FAILED\n"); fprintf(stderr, "Size or SHA-256 mismatch for %ls. Move it aside and retry.\n", finalpath); exit(1); }
    puts("verified");
    return;
  }
  wchar_t partname[MAX_PATHW];
  _snwprintf(partname, MAX_PATHW, L"%ls.part", name_w);
  wjoin(part, MAX_PATHW, dir, partname);
  printf("Downloading %s (%.2f GB)\n", name_a, (double)size / 1e9);
  fflush(stdout);
  wchar_t curl[MAX_PATHW];
  if (!SearchPathW(NULL, L"curl.exe", NULL, MAX_PATHW, curl, NULL)) {
    fprintf(stderr, "curl.exe was not found. Windows 11 ships curl in System32.\n");
    exit(1);
  }
  wbuf b; wb_init(&b);
  wb_puts(&b, L"\"curl.exe\" --fail --location --proto =https --retry 4 --progress-bar --continue-at - --output ");
  wb_arg(&b, part);
  wb_putc(&b, L' ');
  wb_arg(&b, url);
  DWORD pid = 0;
  if (!spawn_capture(curl, b.p, g_root, NULL, 0, 1, -1, &pid)) { free(b.p); fprintf(stderr, "Could not run curl.exe.\n"); exit(1); }
  free(b.p);
  printf("Checking %s ... ", name_a);
  fflush(stdout);
  if (!verify_file(part, size, sha)) {
    printf("FAILED\n");
    fprintf(stderr, "SHA-256 mismatch for %ls. Downloaded file kept as .part.\n", part);
    exit(1);
  }
  MoveFileExW(part, finalpath, MOVEFILE_REPLACE_EXISTING);
  puts("verified");
}

/* Convert RadixArk's Qwen4-35B-A3B-Dflash2 model.safetensors into the Q8_0 GGUF
 * that the launcher expects at models\dflash2\qwen4-dflash2-q8_0.gguf.  The
 * output is byte-identical to scripts/qwen4_dflash_convert.py with the gguf
 * python writer. */
typedef struct {
  char src[128];
  char dst[128];
  int is_codebook;
  int ndim;
  uint64_t shape[2];
  uint64_t start, end;
} dflash_tensor;

static const struct { const char *src, *dst; int cb; } dflash_fixed[] = {
  {"hidden_norm.weight", "enc.output_norm.weight", 0},
  {"norm.weight", "output_norm.weight", 0},
  {"fc.weight", "fc.weight", 0},
  {"candidate_selector.hidden_projection.weight", "selector_hidden.weight", 0},
  {"candidate_selector.predecessor_codebook", "selector_predecessor.weight", 1},
  {"candidate_selector.successor_codebook", "selector_successor.weight", 1},
};
static const struct { const char *src, *dst; int cb; } dflash_parts[] = {
  {"input_layernorm.weight", "attn_norm.weight", 0},
  {"post_attention_layernorm.weight", "ffn_norm.weight", 0},
  {"self_attn.q_norm.weight", "attn_q_norm.weight", 0},
  {"self_attn.k_norm.weight", "attn_k_norm.weight", 0},
  {"self_attn.q_proj.weight", "attn_q.weight", 0},
  {"self_attn.k_proj.weight", "attn_k.weight", 0},
  {"self_attn.v_proj.weight", "attn_v.weight", 0},
  {"self_attn.o_proj.weight", "attn_output.weight", 0},
  {"mlp.gate_proj.weight", "ffn_gate.weight", 0},
  {"mlp.up_proj.weight", "ffn_up.weight", 0},
  {"mlp.down_proj.weight", "ffn_down.weight", 0},
  {"attention_conv.base_kernel", "attn_conv_base", 0},
  {"mlp_conv.base_kernel", "ffn_conv_base", 0},
  {"attention_conv.kernel_projection.weight", "attn_conv_proj.weight", 0},
  {"mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight", 0},
};

static uint16_t xvi_f32_to_f16(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t exp = (x >> 23) & 0xffu;
  uint32_t man = x & 0x7fffffu;
  if (exp == 0xffu) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0u));
  int nex = (int)exp - 127 + 15;
  if (nex >= 31) return (uint16_t)(sign | 0x7c00u);
  if (nex <= 0) {
    if (nex < -10) return (uint16_t)sign;
    man |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - nex);
    uint32_t half = 1u << (shift - 1);
    uint32_t m = man >> shift;
    if ((man & (half | ((1u << shift) - 1))) > half) m++;
    return (uint16_t)(sign | m);
  }
  uint32_t m = man >> 13;
  uint32_t rem = man & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
    m++;
    if (m == 0x400u) { m = 0; nex++; if (nex >= 31) return (uint16_t)(sign | 0x7c00u); }
  }
  return (uint16_t)(sign | ((uint32_t)nex << 10) | m);
}

static float xvi_bf16_to_f32(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static void xvi_put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void xvi_put_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void xvi_put_f32(FILE *f, float v) { fwrite(&v, 4, 1, f); }
static void xvi_put_str(FILE *f, const char *s) { uint64_t n = strlen(s); xvi_put_u64(f, n); fwrite(s, 1, (size_t)n, f); }

static int dflash_parse_tensor(const char *hdr, dflash_tensor *t) {
  char pat[256];
  snprintf(pat, sizeof pat, "\"%s\":{", t->src);
  const char *p = strstr(hdr, pat);
  if (!p) return 0;
  p += strlen(pat);
  const char *dt = strstr(p, "\"dtype\":\"");
  if (!dt || strncmp(dt + 9, "BF16", 4) != 0) return 0;
  const char *sh = strstr(p, "\"shape\":[");
  if (!sh) return 0;
  sh += 9;
  uint64_t dims[4] = {0, 0, 0, 0};
  int nd = 0;
  const char *q = sh;
  while ((*q >= '0' && *q <= '9') && nd < 4) {
    dims[nd++] = strtoull(q, (char **)&q, 10);
    if (*q == ',') q++; else break;
  }
  const char *of = strstr(p, "\"data_offsets\":[");
  if (!of) return 0;
  of += 16;
  char *e = NULL;
  uint64_t a = strtoull(of, &e, 10);
  if (!e || *e != ',') return 0;
  uint64_t b = strtoull(e + 1, &e, 10);
  if (t->is_codebook && (nd != 2 || dims[0] != 248320 || dims[1] != 256)) return 0;
  if (nd == 2) {
    t->ndim = 2;
    t->shape[0] = dims[0];
    t->shape[1] = dims[1];
  } else {
    uint64_t total = 1;
    for (int i = 0; i < nd; i++) total *= dims[i];
    t->ndim = 1;
    t->shape[0] = total;
    t->shape[1] = 0;
  }
  t->start = a;
  t->end = b;
  return 1;
}

static int convert_dflash2_gguf(const wchar_t *st_path, const wchar_t *out_path) {
  FILE *fin = _wfopen(st_path, L"rb");
  if (!fin) { fprintf(stderr, "xvi: cannot open %ls\n", st_path); return 0; }
  uint64_t hlen = 0;
  if (fread(&hlen, 8, 1, fin) != 1 || hlen > (1u << 24)) { fclose(fin); fprintf(stderr, "xvi: bad safetensors header\n"); return 0; }
  char *hdr = (char *)malloc((size_t)hlen + 1);
  if (!hdr || fread(hdr, 1, (size_t)hlen, fin) != hlen) { free(hdr); fclose(fin); fprintf(stderr, "xvi: cannot read safetensors header\n"); return 0; }
  hdr[hlen] = 0;
  uint64_t data_base = 8 + hlen;

  dflash_tensor *ts = (dflash_tensor *)calloc(128, sizeof *ts);
  if (!ts) { free(hdr); fclose(fin); return 0; }
  int nt = 0;
  for (size_t i = 0; i < sizeof dflash_fixed / sizeof dflash_fixed[0]; i++) {
    dflash_tensor *t = &ts[nt++];
    snprintf(t->src, sizeof t->src, "%s", dflash_fixed[i].src);
    snprintf(t->dst, sizeof t->dst, "%s", dflash_fixed[i].dst);
    t->is_codebook = dflash_fixed[i].cb;
  }
  for (int layer = 0; layer < 5; layer++) {
    for (size_t i = 0; i < sizeof dflash_parts / sizeof dflash_parts[0]; i++) {
      dflash_tensor *t = &ts[nt++];
      snprintf(t->src, sizeof t->src, "layers.%d.%s", layer, dflash_parts[i].src);
      snprintf(t->dst, sizeof t->dst, "blk.%d.%s", layer, dflash_parts[i].dst);
      t->is_codebook = dflash_parts[i].cb;
    }
  }
  for (int i = 0; i < nt; i++) {
    if (!dflash_parse_tensor(hdr, &ts[i])) {
      fprintf(stderr, "xvi: unexpected drafter tensor %s\n", ts[i].src);
      free(ts); free(hdr); fclose(fin); return 0;
    }
  }
  free(hdr);

  int tt[128];
  uint64_t nbytes[128], off[128];
  uint64_t cur = 0;
  for (int i = 0; i < nt; i++) {
    dflash_tensor *t = &ts[i];
    if (t->is_codebook) { tt[i] = 30; nbytes[i] = t->end - t->start; }
    else if (t->ndim == 2) { tt[i] = 8; nbytes[i] = (t->shape[0] * t->shape[1] / 32) * 34; }
    else { tt[i] = 0; nbytes[i] = t->shape[0] * 4; }
    off[i] = cur;
    cur += (nbytes[i] + 31) & ~(uint64_t)31;
  }

  FILE *fout = _wfopen(out_path, L"wb");
  if (!fout) { fprintf(stderr, "xvi: cannot write %ls\n", out_path); free(ts); fclose(fin); return 0; }
  xvi_put_u32(fout, 0x46554747u);
  xvi_put_u32(fout, 3);
  xvi_put_u64(fout, (uint64_t)nt);
  xvi_put_u64(fout, 19);
  xvi_put_str(fout, "general.architecture"); xvi_put_u32(fout, 8); xvi_put_str(fout, "dflash");
  xvi_put_str(fout, "dflash.block_count"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 5);
  xvi_put_str(fout, "dflash.embedding_length"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 2048);
  xvi_put_str(fout, "dflash.feed_forward_length"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 6144);
  xvi_put_str(fout, "dflash.attention.head_count"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 16);
  xvi_put_str(fout, "dflash.attention.head_count_kv"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 2);
  xvi_put_str(fout, "dflash.attention.key_length"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 128);
  xvi_put_str(fout, "dflash.attention.value_length"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 128);
  xvi_put_str(fout, "dflash.attention.sliding_window"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 2048);
  xvi_put_str(fout, "dflash.is_causal"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 1);
  xvi_put_str(fout, "dflash.block_size"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 8);
  xvi_put_str(fout, "dflash.mask_token_id"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 248077);
  xvi_put_str(fout, "dflash.selector_top_k"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 16);
  xvi_put_str(fout, "dflash.selector_rank"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 256);
  xvi_put_str(fout, "dflash.conv_kernel_size"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 2);
  xvi_put_str(fout, "dflash.conv_group_size"); xvi_put_u32(fout, 4); xvi_put_u32(fout, 16);
  xvi_put_str(fout, "dflash.rope.freq_base"); xvi_put_u32(fout, 6); xvi_put_f32(fout, 10000000.0f);
  xvi_put_str(fout, "dflash.attention.layer_norm_rms_epsilon"); xvi_put_u32(fout, 6); xvi_put_f32(fout, 1e-6f);
  xvi_put_str(fout, "dflash.target_layers"); xvi_put_u32(fout, 9); xvi_put_u32(fout, 5); xvi_put_u64(fout, 5);
  xvi_put_u32(fout, 19); xvi_put_u32(fout, 23); xvi_put_u32(fout, 27); xvi_put_u32(fout, 31); xvi_put_u32(fout, 35);
  for (int i = 0; i < nt; i++) {
    dflash_tensor *t = &ts[i];
    xvi_put_str(fout, t->dst);
    xvi_put_u32(fout, (uint32_t)t->ndim);
    for (int d = t->ndim - 1; d >= 0; d--) xvi_put_u64(fout, t->shape[d]);
    xvi_put_u32(fout, (uint32_t)tt[i]);
    xvi_put_u64(fout, off[i]);
  }
  {
    long pos = ftell(fout);
    uint64_t pad = ((uint64_t)pos + 31) & ~(uint64_t)31;
    for (uint64_t i = (uint64_t)pos; i < pad; i++) fputc(0, fout);
  }
  unsigned char *raw = (unsigned char *)malloc(1 << 22);
  unsigned char *qb = (unsigned char *)malloc(1 << 22);
  int ok = raw && qb;
  for (int i = 0; ok && i < nt; i++) {
    dflash_tensor *t = &ts[i];
    uint64_t in_bytes = t->end - t->start;
    _fseeki64(fin, (long long)(data_base + t->start), SEEK_SET);
    if (tt[i] == 30) {
      uint64_t left = in_bytes;
      while (left) {
        uint64_t cb = left < (1u << 22) ? left : (1u << 22);
        if (fread(raw, 1, (size_t)cb, fin) != cb) { ok = 0; break; }
        fwrite(raw, 1, (size_t)cb, fout);
        left -= cb;
      }
    } else if (tt[i] == 0) {
      uint64_t n = t->shape[0];
      if (n * 2 > (1u << 22) || fread(raw, 1, (size_t)(n * 2), fin) != n * 2) { ok = 0; break; }
      for (uint64_t j = 0; j < n; j++) {
        uint16_t h;
        memcpy(&h, raw + j * 2, 2);
        float f = xvi_bf16_to_f32(h);
        fwrite(&f, 4, 1, fout);
      }
    } else {
      uint64_t n = t->shape[0] * t->shape[1];
      uint64_t blocks = n / 32;
      uint64_t chunk_blocks = (1u << 22) / 64;
      uint64_t done = 0;
      while (ok && done < blocks) {
        uint64_t cb = blocks - done < chunk_blocks ? blocks - done : chunk_blocks;
        uint64_t elems = cb * 32;
        if (fread(raw, 2, (size_t)elems, fin) != elems) { ok = 0; break; }
        for (uint64_t b = 0; b < cb; b++) {
          const uint16_t *src = (const uint16_t *)raw + b * 32;
          float x[32], amax = 0.0f;
          for (int k = 0; k < 32; k++) {
            float v = xvi_bf16_to_f32(src[k]);
            x[k] = v;
            float a = v < 0 ? -v : v;
            if (a > amax) amax = a;
          }
          float d = amax / 127.0f;
          float id = d == 0.0f ? 0.0f : 1.0f / d;
          uint16_t dh = xvi_f32_to_f16(d);
          unsigned char *blk = qb + b * 34;
          memcpy(blk, &dh, 2);
          for (int k = 0; k < 32; k++) {
            float q = x[k] * id;
            q = q >= 0 ? (float)(int)(q + 0.5f) : -(float)(int)(-q + 0.5f);
            if (q > 127.0f) q = 127.0f;
            if (q < -128.0f) q = -128.0f;
            blk[2 + k] = (unsigned char)(signed char)(int)q;
          }
        }
        fwrite(qb, 34, (size_t)cb, fout);
        done += cb;
      }
    }
  }
  free(raw);
  free(qb);
  free(ts);
  fclose(fout);
  fclose(fin);
  return ok;
}

static void fetch_qwen_drafter(const wchar_t *dfdir) {
  wchar_t out[MAX_PATHW], outpart[MAX_PATHW], cfg[MAX_PATHW], st[MAX_PATHW];
  wjoin(out, MAX_PATHW, dfdir, L"qwen4-dflash2-q8_0.gguf");
  const uint64_t out_size = 539371968ULL;
  const char *out_sha = "0114d93aa790b6d626d0a967e640c0c68183c5c542b135bd82b2f43cd906f223";
  if (is_file(out)) {
    printf("Checking qwen4-dflash2-q8_0.gguf ... ");
    fflush(stdout);
    if (verify_file(out, out_size, out_sha)) { puts("verified"); return; }
    puts("rebuilding");
  }
  fetch_one(dfdir, "config.json", L"radix-config.json", 2072ULL,
            "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
            L"https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json");
  fetch_one(dfdir, "model.safetensors", L"radix-model.safetensors", 790326352ULL,
            "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
            L"https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors");
  wjoin(cfg, MAX_PATHW, dfdir, L"radix-config.json");
  wjoin(st, MAX_PATHW, dfdir, L"radix-model.safetensors");
  wjoin(outpart, MAX_PATHW, dfdir, L"qwen4-dflash2-q8_0.gguf.part");
  printf("Converting RadixArk DFlash2 drafter to Q8_0 GGUF ... ");
  fflush(stdout);
  if (!convert_dflash2_gguf(st, outpart)) {
    puts("FAILED");
    fprintf(stderr, "xvi: drafter conversion failed\n");
    exit(1);
  }
  if (!verify_file(outpart, out_size, out_sha)) {
    puts("FAILED");
    fprintf(stderr, "xvi: converted drafter SHA-256 mismatch\n");
    exit(1);
  }
  MoveFileExW(outpart, out, MOVEFILE_REPLACE_EXISTING);
  DeleteFileW(st);
  DeleteFileW(cfg);
  puts("verified");
}

#define SWIFT_MAIN L"Swift-Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf"
#define SWIFT_PLE  L"Swift-Qwen4-35B-A3B-IQ2_XXS-00002-of-00002.gguf"
#define RCO_MAIN L"Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
#define RCO_PLE  L"Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"

static int qwen_long(void) {
  return g_opt.ctx > 65536 && !g_opt.allow_vram_paging;
}

static void do_fetch(void) {
  mkdirs(g_models);
  wchar_t dir[MAX_PATHW];
  wcopy(dir, MAX_PATHW, g_models);
  if (g_opt.model != 1) {
    puts("Qwen4 35B A3B: downloading/verifying files under models\\");
    const int swift = qwen_long();
    if (swift) {
      fetch_one(dir, "Swift Qwen4 IQ2_XXS", SWIFT_MAIN, 11876524000ULL,
                "974eca695be98d42b9614b0d212885faa7fbc244a17bce61581764d949259d44",
                L"https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/main/IQ2_XXS/" SWIFT_MAIN);
    } else {
      fetch_one(dir, "Qwen4 GSQ-RCO IQ2_S", RCO_MAIN, 13386391840ULL,
                "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
                L"https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/" RCO_MAIN);
    }
    /* Both models share the identical 10.73 GiB Engram table. Verify the
     * destination below regardless of whether the volume allows hard links. */
    wchar_t ple[MAX_PATHW], other[MAX_PATHW];
    wjoin(ple, MAX_PATHW, dir, swift ? SWIFT_PLE : RCO_PLE);
    wjoin(other, MAX_PATHW, dir, swift ? RCO_PLE : SWIFT_PLE);
    if (!is_file(ple) && is_file(other)) CreateHardLinkW(ple, other, NULL);
    fetch_one(dir, "Qwen4 Engram IQ4_NL", swift ? SWIFT_PLE : RCO_PLE, 11520258240ULL,
              "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
              L"https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/main/engram/Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file");
    fetch_one(dir, "mmproj-Qwen4-35B-A3B-F16.gguf",
              L"mmproj-Qwen4-35B-A3B-F16.gguf", 899283104ULL,
              "2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855",
              L"https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-F16.gguf");
    if (g_opt.draft != 0) {
      wchar_t dfdir[MAX_PATHW];
      wjoin(dfdir, MAX_PATHW, g_models, L"dflash2");
      mkdirs(dfdir);
      fetch_qwen_drafter(dfdir);
    }
    puts("Qwen4 model files verified.");
  }
  if (g_opt.model != 0) {
    puts("Muse Glimmer 1.5: downloading/verifying files under models\\");
    fetch_one(dir, "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf",
              L"Muse-Glimmer-1.5-30B-IQ3_XXS.gguf", 11285113248ULL,
              "f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98",
              L"https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/resolve/main/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf");
    if (g_opt.draft != 0) {
      fetch_one(dir, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                L"dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1883980192ULL,
                "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
                L"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    }
    fetch_one(dir, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
              L"mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", 2055298080ULL,
              "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107",
              L"https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf");
    puts("Muse IQ3_XXS weights, Meta INT4-Q4_K drafter and Q8 vision mmproj verified.");
  }
}

/* ---- ROCm environment ---------------------------------------------------- */

static int query_hip_device(const wchar_t *bindir) {
  wchar_t hipinfo[MAX_PATHW];
  wjoin(hipinfo, MAX_PATHW, bindir, L"hipInfo.exe");
  if (!is_file(hipinfo)) return -1;
  wchar_t tmp[MAX_PATHW];
  mkdirs(g_logs);
  wjoin(tmp, MAX_PATHW, g_logs, L"hipinfo.tmp");
  DWORD pid = 0;
  wbuf b; wb_init(&b);
  wb_puts(&b, L"\"hipInfo.exe\"");
  if (!spawn_capture(hipinfo, b.p, bindir, tmp, 1, 0, 15000, &pid)) { free(b.p); return -1; }
  free(b.p);
  HANDLE h = CreateFileW(tmp, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE) return -1;
  char *buf = (char *)malloc(131072);
  DWORD got = 0;
  if (buf) ReadFile(h, buf, 131071, &got, NULL);
  CloseHandle(h);
  DeleteFileW(tmp);
  if (!buf) return -1;
  buf[got] = 0;
  int idx[32], integ[32], n = 0;
  char arch[32][32];
  memset(arch, 0, sizeof arch);
  for (int i = 0; i < 32; i++) { idx[i] = -1; integ[i] = -1; }
  char *save = NULL;
  for (char *line = strtok_r(buf, "\r\n", &save); line; line = strtok_r(NULL, "\r\n", &save)) {
    while (*line == ' ' || *line == '\t') line++;
    if (!strncmp(line, "device#", 7)) {
      if (n < 32) {
        idx[n] = atoi(line + 7);
        integ[n] = -1;
        arch[n][0] = 0;
        n++;
      }
    } else if (n > 0 && !strncmp(line, "gcnArchName:", 12)) {
      const char *p = line + 12;
      while (*p == ' ' || *p == '\t') p++;
      size_t k = 0;
      while (*p && !isspace((unsigned char)*p) && k + 1 < sizeof arch[0]) arch[n - 1][k++] = *p++;
      arch[n - 1][k] = 0;
    } else if (n > 0 && !strncmp(line, "isIntegrated:", 13)) {
      const char *p = line + 13;
      while (*p == ' ' || *p == '\t') p++;
      integ[n - 1] = atoi(p);
    }
  }
  free(buf);
  int pick = -1;
  for (int i = 0; i < n; i++) if (!strcmp(arch[i], "gfx1201") && integ[i] == 0) { pick = idx[i]; break; }
  if (pick < 0) for (int i = 0; i < n; i++) if (!strcmp(arch[i], "gfx1201")) { pick = idx[i]; break; }
  return pick;
}

static void setup_rocm_env(void) {
  wchar_t core[MAX_PATHW], libs[MAX_PATHW];
  int release_runtime = 0;
  wchar_t dll[MAX_PATHW];
  wjoin(dll, MAX_PATHW, g_envbin, L"amdhip64_7.dll");
  if (is_file(dll)) {
    wcopy(core, MAX_PATHW, g_envbin);
    release_runtime = 1;
  } else {
    wjoin(core, MAX_PATHW, g_root, L".rocm-venv\\Lib\\site-packages\\_rocm_sdk_core\\bin");
    wjoin(libs, MAX_PATHW, g_root, L".rocm-venv\\Lib\\site-packages\\_rocm_sdk_libraries\\bin");
  }
  if (release_runtime) {
    prepend_path(core);
    env_default(L"HIP_PATH", core);
    wchar_t hipdll[MAX_PATHW];
    wjoin(hipdll, MAX_PATHW, core, L"amdhip64_7.dll");
    if (!is_file(hipdll)) fprintf(stderr, "xvi: warning: %ls missing; install ROCm or use a release bundle.\n", hipdll);
  } else {
    wchar_t hipdll[MAX_PATHW];
    wjoin(hipdll, MAX_PATHW, core, L"amdhip64_7.dll");
    if (!is_file(hipdll)) {
      fprintf(stderr, "xvi: missing ROCm HIP runtime at %ls\n", core);
      fprintf(stderr, "  Install ROCm wheels (rocm-sdk-core rocm-sdk-libraries rocm-sdk-device-gfx1201) into .rocm-venv or use the release bundle.\n");
      exit(1);
    }
    if (is_dir(libs)) prepend_path(libs);
    prepend_path(core);
    wchar_t p[MAX_PATHW];
    wjoin(p, MAX_PATHW, libs, L"rocblas\\library");
    if (is_dir(p)) env_default(L"ROCBLAS_TENSILE_LIBPATH", p);
    wjoin(p, MAX_PATHW, libs, L"hipblaslt\\library");
    if (is_dir(p)) {
      wchar_t gfx[MAX_PATHW];
      wjoin(gfx, MAX_PATHW, p, L"gfx1201");
      if (is_dir(gfx)) env_default(L"HIPBLASLT_TENSILE_LIBPATH", gfx);
      else env_default(L"HIPBLASLT_TENSILE_LIBPATH", p);
    }
    env_default(L"HIP_PATH", core);
  }
  if (!env_has(L"HIP_VISIBLE_DEVICES")) {
    if (env_has(L"IE_HIP_DEVICE")) {
      wchar_t v[32];
      if (GetEnvironmentVariableW(L"IE_HIP_DEVICE", v, 32)) SetEnvironmentVariableW(L"HIP_VISIBLE_DEVICES", v);
    } else {
      int dev = query_hip_device(core);
      if (dev >= 0) {
        wchar_t v[32];
        _snwprintf(v, 32, L"%d", dev);
        SetEnvironmentVariableW(L"HIP_VISIBLE_DEVICES", v);
      }
    }
  }
  (void)release_runtime;
}

/* ---- model launch plan --------------------------------------------------- */

static const char *QWEN_VC = "7.05,10.8,13.25,15.85,18.0,19.8,21.5,23.6,26.9,29.0,32.8,34.7,36.5,38.3,40.4,41.7";

static void build_server_cmd(int model, wchar_t *weights, wchar_t *drafter, int use_draft,
                             wchar_t *mmproj, int have_mmproj, wbuf *cmd) {
  wb_puts(cmd, L"\"");
  wb_puts(cmd, g_serve);
  wb_puts(cmd, L"\" ");
  wb_arg(cmd, weights);
  add_arg(cmd, L"--backend");
  add_arg(cmd, L"gpu");
  add_arg(cmd, L"--hsaco");
  add_arg(cmd, g_hsaco);
  add_arg(cmd, L"--port");
  wchar_t num[32];
  _snwprintf(num, 32, L"%d", g_opt.port);
  add_arg(cmd, num);
  _snwprintf(num, 32, L"%d", g_opt.ctx);
  add_arg(cmd, L"--ctx");
  add_arg(cmd, num);
  int chunk = g_opt.chunk ? g_opt.chunk : (model == 0 ? QWEN_CHUNK : MUSE_CHUNK);
  _snwprintf(num, 32, L"%d", chunk);
  add_arg(cmd, L"--chunk");
  add_arg(cmd, num);
  add_arg(cmd, L"--name");
  add_arg(cmd, model == 0 ? L"qwen4-35b-a3b" : L"muse-glimmer-1.5-30b");
  if (model == 0) {
    add_arg(cmd, L"--think-temp"); add_arg(cmd, L"0.6");
    add_arg(cmd, L"--temp"); add_arg(cmd, L"0.7");
    add_arg(cmd, L"--top-k"); add_arg(cmd, L"20");
    add_arg(cmd, L"--top-p"); add_arg(cmd, L"0.95");
    add_arg(cmd, L"--effort"); add_arg(cmd, L"medium");
    _snwprintf(num, 32, L"%d", g_opt.ctx < 16384 ? g_opt.ctx : 16384);
    add_arg(cmd, L"--reasoning-budget"); add_arg(cmd, num);
    add_arg(cmd, L"--dry-multiplier"); add_arg(cmd, L"1.05");
  } else {
    add_arg(cmd, L"--temp"); add_arg(cmd, L"1.0");
    add_arg(cmd, L"--top-k"); add_arg(cmd, L"64");
    add_arg(cmd, L"--top-p"); add_arg(cmd, L"0.95");
    add_arg(cmd, L"--effort"); add_arg(cmd, L"low");
    add_arg(cmd, L"--no-think");
  }
  if (have_mmproj) { add_arg(cmd, L"--mmproj"); add_arg(cmd, mmproj); }
  if (use_draft) {
    add_arg(cmd, L"--draft"); add_arg(cmd, L"7");
    add_arg(cmd, L"--dflash"); add_arg(cmd, drafter);
  } else {
    add_arg(cmd, L"--draft"); add_arg(cmd, L"0");
  }
  for (int i = 0; i < g_opt.nextra; i++) add_arg(cmd, g_opt.extra[i]);
}

static void apply_model_env(int model, int use_draft, int have_mmproj) {
  env_force(L"IE_KV_ROT", NULL);
  g_kv_q4 = 0;
  if (model == 0 && !qwen_long()) {
    env_force(L"IE_KV_Q4", NULL);
    env_force(L"IE_KV_Q8", L"1");
  } else {
    const int q8 = env_on(L"IE_KV_Q8");
    const int q4_off = env_has(L"IE_KV_Q4") && !env_on(L"IE_KV_Q4");
    if (q8 || q4_off) {
      env_force(L"IE_KV_Q4", NULL);
      env_force(L"IE_KV_Q8", L"1");
    } else {
      wchar_t q4h[MAX_PATHW];
      wjoin(q4h, MAX_PATHW, g_build, L"ie_kernels_q4.hsaco");
      if (is_file(q4h)) {
        env_force(L"IE_KV_Q4", L"1");
        env_force(L"IE_KV_Q8", L"0");
        wcopy(g_hsaco, MAX_PATHW, q4h);
        g_kv_q4 = 1;
      } else {
        fprintf(stderr, "xvi: warning: %ls missing; falling back to Q8 KV.\n", q4h);
        env_force(L"IE_KV_Q4", NULL);
        env_force(L"IE_KV_Q8", L"1");
      }
    }
  }
  env_force(L"IE_WEBUI", g_webui);
  if (have_mmproj) env_default(L"IE_IMAGE_MAX_TOKENS", L"4096");
  env_default(L"IE_TOK_SEG_CACHE", L"1");
  env_default(L"IE_STREAM_PACE", L"0");
  if (g_opt.allow_vram_paging) {
    env_force(L"IE_RESIDENT_LUID", NULL);
    env_default(L"IE_KV_GROW", L"1");
  } else {
    /* Allocate both complete device arrays once, including verification
     * room. No new KV mappings, pinned history or layer offload later. */
    env_force(L"IE_STREAM", L"1");
    env_force(L"IE_KV_GROW", L"0");
    env_force(L"IE_QWEN4_KV_HOST", L"0");
    env_force(L"IE_EMBED_HOST", L"0");
    env_force(L"IE_HOST_SET", NULL);
    env_force(L"IE_HOST_LAYERS", L"0");
    env_force(L"IE_SNAP_HOST", L"1");
    env_force(L"IE_GDN_RECORDS", L"1");
  }
  env_default(L"IE_KV_CHUNK_MB", L"2");
  env_default(L"IE_KV_PREMAP", L"1024");
  if (model == 0) {
    env_default(L"IE_SLAB_MB", g_opt.allow_vram_paging ? L"32" : L"8");
    env_default(L"IE_DSA", L"1");
    /* Leave IE_DSA_TOPK unset by default: the backend uses the model native index top-k. */
    env_default(L"IE_DSA_SCORE_WG", L"128");
    env_default(L"IE_DSA_WG", L"192");
    env_default(L"IE_QWEN4_EMBED_BF16", L"1");
    if (qwen_long()) {
      env_force(L"IE_QWEN4_EMBED_IQ4NL", L"1");
      env_default(L"IE_PF", L"0");
    }
    if (g_opt.allow_vram_paging && g_opt.ctx > 65536) {
      env_default(L"IE_QWEN4_KV_HOST", L"10");
      env_default(L"IE_QWEN4_KV_SPARSE_FROM", L"2048");
    }
    /* Each Qwen GDN checkpoint consumes another 90 MiB in system RAM,
     * competing with the memory-mapped Engram table on a 32 GiB host. */
    env_default(L"IE_CACHE_CKPT", qwen_long() ? L"3" : L"10");
    env_default(L"IE_CACHE_EVERY", qwen_long() ? L"65536" : L"8192");
    env_default(L"IE_CACHE_TAIL", L"128");
    env_default(L"IE_PREFILL_PROGRESS", L"8192");
    if (use_draft) {
      /* Smaller proposal-only head leaves room for the target's full
       * vocabulary and fixed KV. Verification still uses every target row.
       * The single-token prefetch queue is redundant for batched verification. */
      env_default(L"IE_DRAFT_VOCAB", g_opt.allow_vram_paging ? L"65536" : L"32768");
      if (!g_opt.allow_vram_paging) env_default(L"IE_PF", L"0");
      env_default(L"IE_DFLASH_HEAD", L"q8");
      env_default(L"IE_TREE_B", L"7");
      env_default(L"IE_DFLASH_N", L"7");
      env_default_a(L"IE_TREE_VC", QWEN_VC);
      env_default(L"IE_TREE_TD", L"1.95");
      env_default(L"IE_TREE_KV_MS", L"0.000015");
    }
  } else {
    if (is_file(g_saluki)) env_default(L"IE_SALUKI_KERNELS", g_saluki);
    env_default(L"IE_SLAB_MB", L"32");
    env_default(L"IE_MUSE_ATTN_NS", L"8");
    env_default(L"IE_CACHE_CKPT", L"8");
    env_default(L"IE_CACHE_EVERY", L"16384");
    env_default(L"IE_CACHE_TAIL", L"96");
    env_default(L"IE_PREFILL_PROGRESS", L"2048");
    env_default(L"IE_KV_SHRINK", L"1");
    if (use_draft) {
      if (!g_opt.allow_vram_paging) env_force(L"IE_MUSE_DRAFT_Q8_CONV", L"1");
      env_default(L"IE_DFLASH_N", L"7");
      env_default(L"IE_DRAFT_VOCAB", L"32768");
      env_default(L"IE_DFLASH_HEAD", L"raw");
      env_default(L"IE_DFLASH_TREE", L"0");
      env_default(L"IE_DFLASH_AUTO", L"0");
      env_default(L"IE_DFLASH_PMIN", L"0.3");
      env_default(L"IE_DF_KV_F16", L"1");
    }
  }
}

/* Avoid unloading a usable model when its replacement cannot fit. Only
 * credit the server's dedicated bytes, or local charge on older builds. If stats are absent
 * (an older build), at least reject requests larger than the whole card.
 * A second, independent sample after shutdown determines the actual fit. */
static int can_replace(int gpu_override, int draft, xvi_profile *preview) {
  if (g_opt.allow_vram_paging) return 1;
  uint64_t cap, used;
  LUID luid;
  if (gpu_override || !xvi_vram_sample(&cap, &used, &luid)) return 0;
  uint64_t available = cap;
  char body[2048];
  int code;
  if (http_get(g_opt.port, "/stats", body, sizeof body, &code) && code == 200) {
    const char *key = "\"dedicated_bytes\":";
    const char *p = strstr(body, key);
    if (!p) {
      key = "\"local_bytes\":";
      p = strstr(body, key);
    }
    if (p) {
      const uint64_t reclaim = strtoull(p + strlen(key), NULL, 10);
      available = cap - used + (reclaim < used ? reclaim : used);
    }
  }
  const xvi_profile fit = xvi_fit(available, g_opt.model, g_kv_q4, draft, g_opt.draft,
                                  g_opt.explicit_ctx ? g_opt.ctx : 0, DEFAULT_CTX, g_opt.chunk);
  if (preview) *preview = fit;
  return fit.ctx != 0;
}

static int choose_profile(int gpu_override, int *draft, int *chunk) {
  if (g_opt.allow_vram_paging) {
    fputs("xvi: VRAM guard disabled. Host staging and Windows paging are possible.\n", stderr);
    return 1;
  }
  uint64_t cap, used;
  LUID luid;
  if (gpu_override || !xvi_vram_sample(&cap, &used, &luid)) {
    fputs("xvi: cannot verify dedicated memory for a single automatically selected AMD GPU. "
          "Check device overrides and Windows counters, or pass --allow-vram-paging.\n", stderr);
    return 0;
  }
  const uint64_t available = cap - used;
  const xvi_profile p = xvi_fit(available, g_opt.model, g_kv_q4, *draft, g_opt.draft,
                                 g_opt.explicit_ctx ? g_opt.ctx : 0, DEFAULT_CTX, g_opt.chunk);
  fprintf(stderr, "xvi: %.2f GiB dedicated VRAM free. ", available / 1073741824.0);
  if (!p.ctx) {
    const int floor = g_opt.ctx;
    const uint64_t need = xvi_resident_need(g_opt.model, g_opt.draft > 0, g_kv_q4, floor, g_opt.chunk ? g_opt.chunk : 512);
    fprintf(stderr, "Requested profile needs at least %.2f GiB including headroom. Free VRAM, "
                    "request a smaller --ctx, or pass --allow-vram-paging.\n", need / 1073741824.0);
    return 0;
  }
  wchar_t id[24];
  _snwprintf(id, 24, L"%08x%08x", (unsigned)luid.HighPart, (unsigned)luid.LowPart);
  env_force(L"IE_RESIDENT_LUID", id);
  g_opt.ctx = p.ctx;
  *chunk = g_opt.chunk = p.chunk;
  *draft = p.draft;
  fprintf(stderr, "%s, %d tokens, chunk %d, %.2f GiB estimated including %llu MiB headroom.\n",
          p.draft ? "DFlash" : "Direct", p.ctx, p.chunk, p.need / 1073741824.0, xvi_margin(p.draft, p.chunk) / XVI_MIB);
  return 1;
}

static int ask_model(void) {
  for (;;) {
    printf("\nSelect model:\n  1) Qwen4 35B A3B  (Q4 KV at 256K, vision, tools)\n  2) Muse Glimmer 1.5 30B  (auto Q4 KV, vision, tools)\nChoice [1/2]: ");
    fflush(stdout);
    char line[64];
    if (!fgets(line, sizeof line, stdin)) { puts(""); return -1; }
    char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '1' || *p == 'q' || *p == 'Q') return 0;
    if (*p == '2' || *p == 'm' || *p == 'M') return 1;
    if (!*p || *p == '\n' || *p == '\r') return 0;
    puts("Enter 1 or 2.");
  }
}

static int parse_args(int argc, wchar_t **argv) {
  g_opt.model = -1;
  g_opt.port = DEFAULT_PORT;
  g_opt.ctx = DEFAULT_CTX;
  g_opt.draft = -1;
  for (int i = 1; i < argc; i++) {
    const wchar_t *a = argv[i];
    if (!wcscmp(a, L"--qwen") || !wcscmp(a, L"-qwen") || !wcscmp(a, L"qwen")) g_opt.model = 0;
    else if (!wcscmp(a, L"--muse") || !wcscmp(a, L"-muse") || !wcscmp(a, L"muse")) g_opt.model = 1;
    else if (!wcscmp(a, L"--nowebui") || !wcscmp(a, L"--no-webui") || !wcscmp(a, L"--headless")) g_opt.noweb = 1;
    else if (!wcscmp(a, L"--show-console") || !wcscmp(a, L"--showcmd") || !wcscmp(a, L"--console") || !wcscmp(a, L"--show")) g_opt.show_console = 1;
    else if (!wcscmp(a, L"--no-console") || !wcscmp(a, L"--nocmd") || !wcscmp(a, L"--hide-console")) g_opt.show_console = 0;
    else if (!wcscmp(a, L"--no-draft") || !wcscmp(a, L"--nodraft") || !wcscmp(a, L"--no-dflash")) g_opt.draft = 0;
    else if (!wcscmp(a, L"--allow-vram-paging")) g_opt.allow_vram_paging = 1;
    else if (!wcscmp(a, L"--draft")) {
      if (i + 1 < argc) {
        const wchar_t *v = argv[++i];
        if (!_wcsicmp(v, L"off") || !wcscmp(v, L"0")) g_opt.draft = 0;
        else if (!_wcsicmp(v, L"on") || !wcscmp(v, L"1")) g_opt.draft = 1;
        else { fprintf(stderr, "xvi: --draft expects on/off\n"); return 0; }
      } else g_opt.draft = 1;
    }
    else if (!wcsncmp(a, L"--draft=", 8)) {
      const wchar_t *v = a + 8;
      if (!_wcsicmp(v, L"off") || !wcscmp(v, L"0")) g_opt.draft = 0;
      else if (!_wcsicmp(v, L"on") || !wcscmp(v, L"1")) g_opt.draft = 1;
      else { fprintf(stderr, "xvi: --draft expects on/off\n"); return 0; }
    }
    else if (!wcscmp(a, L"--port") || !wcscmp(a, L"-Port")) {
      if (i + 1 >= argc || !parse_int(argv[++i], &g_opt.port) || g_opt.port < 1 || g_opt.port > 65535) { fprintf(stderr, "xvi: invalid --port\n"); return 0; }
    } else if (!wcsncmp(a, L"--port=", 7)) {
      if (!parse_int(a + 7, &g_opt.port) || g_opt.port < 1 || g_opt.port > 65535) { fprintf(stderr, "xvi: invalid --port\n"); return 0; }
    } else if (!wcscmp(a, L"--ctx") || !wcscmp(a, L"-Ctx")) {
      g_opt.explicit_ctx = 1;
      if (i + 1 >= argc || !parse_int(argv[++i], &g_opt.ctx) || g_opt.ctx < 64) { fprintf(stderr, "xvi: invalid --ctx\n"); return 0; }
    } else if (!wcsncmp(a, L"--ctx=", 6)) {
      g_opt.explicit_ctx = 1;
      if (!parse_int(a + 6, &g_opt.ctx) || g_opt.ctx < 64) { fprintf(stderr, "xvi: invalid --ctx\n"); return 0; }
    } else if (!wcscmp(a, L"--chunk") || !wcscmp(a, L"-Chunk")) {
      if (i + 1 >= argc || !parse_int(argv[++i], &g_opt.chunk) || g_opt.chunk < 1 || g_opt.chunk > 4096) { fprintf(stderr, "xvi: invalid --chunk\n"); return 0; }
    } else if (!wcsncmp(a, L"--chunk=", 8)) {
      if (!parse_int(a + 8, &g_opt.chunk) || g_opt.chunk < 1 || g_opt.chunk > 4096) { fprintf(stderr, "xvi: invalid --chunk\n"); return 0; }
    } else if (!wcscmp(a, L"--restart") || !wcscmp(a, L"-Restart")) g_opt.restart = 1;
    else if (!wcscmp(a, L"--dry-run") || !wcscmp(a, L"-DryRun")) g_opt.dry_run = 1;
    else if (!wcscmp(a, L"--status") || !wcscmp(a, L"-status")) g_opt.action = 1;
    else if (!wcscmp(a, L"--stop") || !wcscmp(a, L"-stop")) g_opt.action = 2;
    else if (!wcscmp(a, L"--help") || !wcscmp(a, L"-h") || !wcscmp(a, L"/?")) g_opt.action = 3;
    else if (!wcscmp(a, L"--version") || !wcscmp(a, L"-V")) g_opt.action = 4;
    else if (!wcscmp(a, L"--fetch") || !wcscmp(a, L"-fetch")) g_opt.action = 5;
    else if (!wcscmp(a, L"--reasoning-budget") || !wcscmp(a, L"--dry-multiplier")) {
      if (i + 1 >= argc || argv[i + 1][0] == L'-' || g_opt.nextra > 126) {
        fprintf(stderr, "xvi: %ls expects a value\n", a);
        return 0;
      }
      g_opt.extra[g_opt.nextra++] = a;
      g_opt.extra[g_opt.nextra++] = argv[++i];
    } else if (!wcscmp(a, L"--")) {
      for (i++; i < argc; i++) if (g_opt.nextra < 128) g_opt.extra[g_opt.nextra++] = argv[i];
    } else if (!wcsncmp(a, L"--", 2) || a[0] == L'-') {
      if (g_opt.nextra < 128) g_opt.extra[g_opt.nextra++] = argv[i];
    } else {
      fprintf(stderr, "xvi: unknown argument '%ls' (try --help)\n", a);
      return 0;
    }
  }
  if (!g_opt.allow_vram_paging) {
    /* The server parses the last occurrence. Do not let an extra argument
     * silently replace the configuration admitted by the launcher. */
    const wchar_t *owned[] = {L"--backend", L"--hsaco", L"--port", L"--ctx", L"--chunk",
                              L"--draft", L"--mtp", L"--dflash", L"--dspark", L"--mmproj"};
    for (int i = 0; i < g_opt.nextra; i++) {
      for (size_t j = 0; j < sizeof owned / sizeof owned[0]; j++) {
        if (wcscmp(g_opt.extra[i], owned[j])) continue;
        fprintf(stderr, "xvi: the resident launcher controls %ls. Remove it from the extra server arguments.\n", owned[j]);
        return 0;
      }
    }
  }
  return 1;
}

static void print_server_command(int model, wchar_t *weights, wchar_t *drafter, int use_draft,
                                 wchar_t *mmproj, int have_mmproj) {
  wbuf b; wb_init(&b);
  build_server_cmd(model, weights, drafter, use_draft, mmproj, have_mmproj, &b);
  char *cmd8 = (char *)malloc((b.n * 4 + 16) * sizeof(char));
  if (cmd8) {
    utf8(b.p, cmd8, b.n * 4 + 16);
    printf("%s\n", cmd8);
    free(cmd8);
  }
  free(b.p);
}

int main(void) {
  SetConsoleOutputCP(CP_UTF8);
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa)) { fprintf(stderr, "xvi: WSAStartup failed\n"); return 1; }
  int argc = 0;
  wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
  if (!argv) { fprintf(stderr, "xvi: CommandLineToArgvW failed\n"); return 1; }
  if (!parse_args(argc, argv)) { LocalFree(argv); return 2; }
  wchar_t exe[MAX_PATHW];
  DWORD elen = GetModuleFileNameW(NULL, exe, MAX_PATHW);
  if (!elen || elen >= MAX_PATHW || !resolve_root(exe)) {
    fprintf(stderr, "xvi: cannot locate engine\\build\\ie-serve.exe next to the executable.\n");
    fprintf(stderr, "Put xvi.exe in the release or repository root next to engine\\ and models\\.\n");
    LocalFree(argv);
    return 1;
  }
  if (g_opt.action == 3) { print_usage(); LocalFree(argv); WSACleanup(); return 0; }
  if (g_opt.action == 4) { printf("xvi %s\n", XVI_VERSION); LocalFree(argv); WSACleanup(); return 0; }
  if (g_opt.action == 5) { do_fetch(); LocalFree(argv); WSACleanup(); return 0; }

  if (g_opt.action == 2) { /* stop */
    server_state st;
    if (running_state(g_opt.port, &st)) {
      stop_pid(st.pid, st.model, 1);
      clear_state(g_opt.port);
    } else {
      printf("No xvi server on port %d.\n", g_opt.port);
    }
    LocalFree(argv);
    WSACleanup();
    return 0;
  }
  if (g_opt.action == 1) { /* status */
    server_state st;
    int running = running_state(g_opt.port, &st);
    char body[8192];
    int stc = 0;
    if (http_get(g_opt.port, "/v1/models", body, sizeof body, &stc) && stc == 200) {
      print_state_status(&st, body, running ? st.pid : 0);
      if (running && !print_residency(g_opt.port)) { LocalFree(argv); WSACleanup(); return 1; }
    } else if (running) {
      print_state_status(&st, NULL, st.pid);
    } else {
      printf("xvi is not running on port %d.\n", g_opt.port);
    }
    LocalFree(argv);
    WSACleanup();
    return 0;
  }

  if (g_opt.model < 0) {
    g_opt.model = ask_model();
    if (g_opt.model < 0) { LocalFree(argv); WSACleanup(); return 1; }
  }
  mkdirs(g_logs);
  int gpu_override = env_has(L"HIP_VISIBLE_DEVICES") || env_has(L"IE_HIP_DEVICE") ||
                       env_has(L"ROCR_VISIBLE_DEVICES") || env_has(L"CUDA_VISIBLE_DEVICES") ||
                       env_has(L"GPU_DEVICE_ORDINAL");
  setup_rocm_env();

  wchar_t weights[MAX_PATHW], drafter[MAX_PATHW], mmproj[MAX_PATHW], second[MAX_PATHW];
  int have_mmproj = 0;
  if (g_opt.model == 0) {
    wjoin(weights, MAX_PATHW, g_models, qwen_long() ? SWIFT_MAIN : RCO_MAIN);
    wjoin(second, MAX_PATHW, g_models, qwen_long() ? SWIFT_PLE : RCO_PLE);
    wjoin(drafter, MAX_PATHW, g_models, L"dflash2\\qwen4-dflash2-q8_0.gguf");
    wjoin(mmproj, MAX_PATHW, g_models, L"mmproj-Qwen4-35B-A3B-F16.gguf");
    if (!is_file(weights)) { fprintf(stderr, "xvi: missing %ls (run xvi.exe --qwen --fetch)\n", weights); LocalFree(argv); WSACleanup(); return 1; }
    if (!is_file(second)) { fprintf(stderr, "xvi: missing matching Engram shard %ls (run xvi.exe --qwen --fetch)\n", second); LocalFree(argv); WSACleanup(); return 1; }
  } else {
    wjoin(weights, MAX_PATHW, g_models, L"Muse-Glimmer-1.5-30B-IQ3_XXS.gguf");
    wjoin(drafter, MAX_PATHW, g_models, L"dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    wjoin(mmproj, MAX_PATHW, g_models, L"mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf");
    if (!is_file(weights)) { fprintf(stderr, "xvi: missing %ls (run xvi.exe --muse --fetch)\n", weights); LocalFree(argv); WSACleanup(); return 1; }
  }
  if (is_file(mmproj)) have_mmproj = 1; else mmproj[0] = 0;
  int has_draft = is_file(drafter);
  int use_draft;
  if (g_opt.draft == 0) use_draft = 0;
  else if (g_opt.draft == 1) {
    if (!has_draft) { fprintf(stderr, "xvi: missing drafter %ls\n", drafter); LocalFree(argv); WSACleanup(); return 1; }
    use_draft = 1;
  } else {
    use_draft = has_draft;
  }
  int chunk = g_opt.chunk ? g_opt.chunk : (g_opt.model == 0 ? QWEN_CHUNK : MUSE_CHUNK);
  if (use_draft && (g_opt.draft > 0 || g_opt.allow_vram_paging) && chunk < 16) { fprintf(stderr, "xvi: DFlash needs --chunk 16 or larger\n"); LocalFree(argv); WSACleanup(); return 1; }
  if (!use_draft && !has_draft && g_opt.draft < 0) {
    fprintf(stderr, "xvi: warning: drafter %ls not found; running direct decode.\n", drafter);
  }
  apply_model_env(g_opt.model, 0, have_mmproj);
  if (!is_file(g_serve) || !is_file(g_hsaco)) { fprintf(stderr, "xvi: missing %ls or %ls\n", g_serve, g_hsaco); LocalFree(argv); WSACleanup(); return 1; }
  wchar_t stdout_path[MAX_PATHW], stderr_path[MAX_PATHW], name[64];
  _snwprintf(name, 64, L"xvi-%d.out", g_opt.port);
  wjoin(stdout_path, MAX_PATHW, g_logs, name);
  _snwprintf(name, 64, L"xvi-%d.log", g_opt.port);
  wjoin(stderr_path, MAX_PATHW, g_logs, name);

  server_state st;
  int have_running = running_state(g_opt.port, &st);
  if (g_opt.dry_run) {
    if (have_running) {
      xvi_profile preview = {0};
      if (!can_replace(gpu_override, use_draft, &preview)) {
        fputs("xvi: cannot verify enough VRAM for the replacement. The current server is still running.\n", stderr);
        LocalFree(argv); WSACleanup(); return 1;
      }
      if (preview.ctx) {
        use_draft = preview.draft;
        chunk = g_opt.chunk = preview.chunk;
        fprintf(stderr, "xvi: projected profile. Free VRAM is rechecked after unloading.\n");
      }
    } else if (!choose_profile(gpu_override, &use_draft, &chunk)) {
      LocalFree(argv); WSACleanup(); return 1;
    }
    apply_model_env(g_opt.model, use_draft, have_mmproj);
    printf("root: %ls\n", g_root);
    printf("model: %s  ctx=%d  chunk=%d  draft=%d  mmproj=%d\n", g_opt.model == 0 ? "qwen" : "muse", g_opt.ctx, chunk, use_draft, have_mmproj);
    printf("log: %ls\n", stderr_path);
    print_server_command(g_opt.model, weights, drafter, use_draft, mmproj, have_mmproj);
    LocalFree(argv);
    WSACleanup();
    return 0;
  }

  if (have_running) {
    if (!g_opt.restart && !g_opt.nextra && st.model == g_opt.model && st.resident == !g_opt.allow_vram_paging &&
        st.kv == g_kv_q4 && st.ctx == g_opt.ctx &&
        (!g_opt.chunk || st.chunk == chunk) && (g_opt.draft < 0 || st.draft == g_opt.draft)) {
      char body[8192];
      if (fetch_models(g_opt.port, body, sizeof body, 1500)) {
        print_state_status(&st, body, st.pid);
        if (!print_residency(g_opt.port)) { LocalFree(argv); WSACleanup(); return 1; }
        if (!g_opt.noweb) {
          char url[128];
          snprintf(url, sizeof url, "http://127.0.0.1:%d/", g_opt.port);
          ShellExecuteA(NULL, "open", url, NULL, NULL, SW_SHOWNORMAL);
        }
        LocalFree(argv);
        WSACleanup();
        return 0;
      }
    }
    if (!can_replace(gpu_override, use_draft, NULL)) {
      fputs("xvi: cannot verify enough VRAM for the replacement. The current server is still running.\n", stderr);
      LocalFree(argv); WSACleanup(); return 1;
    }
    stop_pid(st.pid, st.model, 1);
    clear_state(g_opt.port);
  }
  /* port conflict check before starting */
  {
    char tmp[256];
    int code = 0;
    if (http_get(g_opt.port, "/v1/models", tmp, sizeof tmp, &code)) {
      fprintf(stderr, "xvi: port %d is already in use by another service. Choose another --port.\n", g_opt.port);
      LocalFree(argv);
      WSACleanup();
      return 1;
    }
  }
  if (!choose_profile(gpu_override, &use_draft, &chunk)) {
    LocalFree(argv); WSACleanup(); return 1;
  }
  apply_model_env(g_opt.model, use_draft, have_mmproj);
  wbuf cmd; wb_init(&cmd);
  build_server_cmd(g_opt.model, weights, drafter, use_draft, mmproj, have_mmproj, &cmd);
  printf("Loading %s  |  %s KV  |  %d context  |  chunk %d  |  DFlash2 %s%s\n",
         g_opt.model == 0 ? "qwen4-35b-a3b" : "muse-glimmer-1.5-30b", g_kv_q4 ? "Q4" : "Q8",
         g_opt.ctx, chunk, use_draft ? "on" : "off", have_mmproj ? "  |  vision" : "");
  fflush(stdout);
  wchar_t app[MAX_PATHW];
  wcopy(app, MAX_PATHW, g_serve);
  SECURITY_ATTRIBUTES sa;
  memset(&sa, 0, sizeof sa);
  sa.nLength = sizeof sa;
  sa.bInheritHandle = TRUE;
  HANDLE hin = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  HANDLE hout = CreateFileW(stdout_path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  HANDLE herr = CreateFileW(stderr_path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  if (hin == INVALID_HANDLE_VALUE || hout == INVALID_HANDLE_VALUE || herr == INVALID_HANDLE_VALUE) {
    fprintf(stderr, "xvi: cannot create log or NUL handles under %ls\n", g_logs);
    if (hin != INVALID_HANDLE_VALUE) CloseHandle(hin);
    if (hout != INVALID_HANDLE_VALUE) CloseHandle(hout);
    if (herr != INVALID_HANDLE_VALUE) CloseHandle(herr);
    free(cmd.p);
    LocalFree(argv);
    WSACleanup();
    return 1;
  }
  STARTUPINFOEXW si;
  memset(&si, 0, sizeof si);
  si.StartupInfo.cb = sizeof si;
  si.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
  si.StartupInfo.wShowWindow = g_opt.show_console ? SW_SHOWNORMAL : SW_HIDE;
  si.StartupInfo.hStdInput = hin;
  si.StartupInfo.hStdOutput = hout;
  si.StartupInfo.hStdError = herr;
  HANDLE inherit[3] = {hin, hout, herr};
  SIZE_T attr_size = 0;
  InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
  LPPROC_THREAD_ATTRIBUTE_LIST attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size);
  int attr_ok = attrs && InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size) &&
                UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit,
                                          sizeof(inherit), NULL, NULL);
  if (attr_ok) si.lpAttributeList = attrs;
  PROCESS_INFORMATION pi;
  memset(&pi, 0, sizeof pi);
  DWORD proc_flags = (g_opt.show_console ? CREATE_NEW_CONSOLE : CREATE_NO_WINDOW) |
                     (attr_ok ? EXTENDED_STARTUPINFO_PRESENT : 0);
  BOOL ok = CreateProcessW(app, cmd.p, NULL, NULL, TRUE, proc_flags,
                           NULL, g_root, &si.StartupInfo, &pi);
  if (attrs) {
    if (attr_ok) DeleteProcThreadAttributeList(attrs);
    free(attrs);
  }
  CloseHandle(hin);
  CloseHandle(hout);
  CloseHandle(herr);
  free(cmd.p);
  if (!ok) {
    fprintf(stderr, "xvi: CreateProcessW failed (error %lu). Check %ls\n", (unsigned long)GetLastError(), g_serve);
    LocalFree(argv);
    WSACleanup();
    return 1;
  }
  CloseHandle(pi.hThread);
  memset(&st, 0, sizeof st);
  st.pid = pi.dwProcessId;
  st.model = g_opt.model;
  st.port = g_opt.port;
  st.ctx = g_opt.ctx;
  st.chunk = chunk;
  st.draft = use_draft;
  st.kv = g_kv_q4;
  st.resident = !g_opt.allow_vram_paging;
  st.valid = 1;
  write_state(&st);
  char body[8192];
  ULONGLONG t0 = GetTickCount64();
  int ready = 0, opened = 0;
  double last_pct = -1.0;
  char last_phase[48] = "";
  for (;;) {
    if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) break;
    if (GetTickCount64() - t0 > 300000) break;
    {
      char phase[48] = "";
      double pct = 0.0;
      int log_ready = 0;
      if (read_load_progress(stderr_path, phase, sizeof phase, &pct)) {
        log_ready = pct >= 100.0 && !strcmp(phase, "ready");
        if (pct != last_pct || strcmp(phase, last_phase)) {
          last_pct = pct;
          snprintf(last_phase, sizeof last_phase, "%s", phase);
          if (!g_opt.noweb && !opened && log_ready == 0) {
            int code = 0;
            if (http_get(g_opt.port, "/load-progress", body, sizeof body, &code) && code == 200 && strstr(body, "\"phase\"")) {
              char url[128];
              snprintf(url, sizeof url, "http://127.0.0.1:%d/", g_opt.port);
              opened = (INT_PTR)ShellExecuteA(NULL, "open", url, NULL, NULL, SW_SHOWNORMAL) > 32;
            }
          }
          if (!log_ready) {
            int fill = (int)(pct * 32.0 / 100.0 + 0.5);
            if (fill < 0) fill = 0;
            if (fill > 32) fill = 32;
            char bar[40];
            for (int k = 0; k < 32; k++) bar[k] = k < fill ? '#' : '.';
            bar[32] = 0;
            printf("\r[%s] %5.1f%%  %-24s", bar, pct, phase);
            fflush(stdout);
          }
        }
      }
      if (log_ready) {
        int code = 0;
        if (http_get(g_opt.port, "/v1/models", body, sizeof body, &code) && code == 200 &&
            strstr(body, g_opt.model == 0 ? "qwen4-35b-a3b" : "muse-glimmer-1.5-30b")) { ready = 1; break; }
      }
    }
    Sleep(120);
  }
  if (ready) { printf("\r[################################] 100.0%%  ready                   \n"); fflush(stdout); }
  if (!ready) {
    DWORD ec = 1;
    GetExitCodeProcess(pi.hProcess, &ec);
    if (ec == STILL_ACTIVE) {
      TerminateProcess(pi.hProcess, 1);
      WaitForSingleObject(pi.hProcess, 5000);
    }
    CloseHandle(pi.hProcess);
    clear_state(g_opt.port);
    fprintf(stderr, "xvi: server did not become ready. Last log lines (%ls):\n", stderr_path);
    print_log_tail(g_opt.port, 18);
    LocalFree(argv);
    WSACleanup();
    return 1;
  }
  CloseHandle(pi.hProcess);
  print_state_status(&st, body, st.pid);
  if (!g_opt.noweb && !opened) {
    char url[128];
    snprintf(url, sizeof url, "http://127.0.0.1:%d/", g_opt.port);
    ShellExecuteA(NULL, "open", url, NULL, NULL, SW_SHOWNORMAL);
  }
  LocalFree(argv);
  WSACleanup();
  return 0;
}

