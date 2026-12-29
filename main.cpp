// main_국제_v6_면위게이트 : 국제_v5_1회차폴백 + 최종안 후보 비교
// 짝 : cumian_국제_v6_면위게이트.cpp (.cu 로 바꿔서 빌드)
// 바뀐 것 (v5 대비, "(국제v6)" 표시한 곳만)
//   - PRESET 11 = pl (면 위 기준점만), 12 = gt (게이트만), 13 = pg (둘 다 = 최종안)
//   - SIGMA_T_SMALL : 게이트가 켜진 곳의 표면 방향 폭
//   - 기본 실행 = nb / pl / gt / pg, 데이터 3개 모두
//   - 저장 이름 intl6, 평가표 eval_intl6.csv, 로그에 [게이트] 한 줄
// (아래는 v5 머리 주석)
// main_국제_v5_1회차폴백 : 국제_v4_방향상쇄 + 1회차에만 섞기 비교
// 짝 : cumian_국제_v5_1회차폴백.cpp (.cu 로 바꿔서 빌드)
// 바뀐 것 (v4 대비, "(국제v5)" 표시한 줄만)
//   - PRESET 10 = r1 (1회차에만 섞기)
//   - 기본 실행 = it3 (매 회차 섞기) / nb (섞기 없음) / r1, 데이터 3개 모두, SIGMA_T = 4
//   - 저장 이름 intl5, 평가표 eval_intl5.csv
// (아래는 v4 머리 주석)
// main_국제_v4_방향상쇄 : 국제_v3_배율비계단 + 판과 모서리를 가르는 새 신호 c (방향 상쇄) 비교
// 짝 : cumian_국제_v4_방향상쇄.cpp (.cu 로 바꿔서 빌드)
// 바뀐 것 (v3 대비, "(국제v4)" 표시한 줄만)
//   - PRESET 8 = c (c 로 판이라 본 곳만 섞기), 9 = nb (섞기 없음). useQ -> gate
//   - 기본 실행 = it3 (늘 섞기) / q / c / nb.  저장 이름 intl4, 평가표 eval_intl4.csv
// (아래는 v3 머리 주석)
// main_국제_v3_배율비계단 : 국제_v2 (binary new 브랜치 e9e96d4) + 2차 커널의 크기·모양 정하는 식 후보 비교
// 짝 : cumian_국제_v3_배율비계단.cpp (.cu 로 바꿔서 빌드)
// 바뀐 것 (main_국제_v2 대비, "(국제v3)" 표시한 줄만)
//   - PRESET 4 ~ 7 추가 : q (Q 만) / d (D 만) / qd (Q + D) / cov (통째). 0 ~ 3 은 그대로
//   - RUN_FILES : 앞에서부터 몇 개 데이터를 돌릴지. 가벼운 테스트라 1 (bighead 만)
//   - RUN_WHIT  : Whitaker 비교를 돌릴지. 가벼운 테스트라 0
//   - 저장 이름 intl3qd, 평가표 eval_intl3qd.csv
// (아래는 main_국제_v2 머리 주석)
// main_국제_v2_진단평가세부 : 국제_v1 + (0-2) 폴백 화소 표시 + (0-1) 원본 CT 기준 정량 평가 + (1-4) 세부 모드 + (1-5) Whitaker 비교
// 짝 : cumian_국제_v2_진단평가세부.cpp (.cu 로 바꿔서 빌드)
// 바뀐 것 (main_국제_v1 대비)
//   - 설정 상수 : MARK_FALLBACK / DETAIL_* / EVAL_REF, REF_* (아래 "국제v2 설정" 묶음)
//   - FileRead : EVAL_REF = 1 이면 이진화 전 원본 값을 refHost 에 float 로 같이 보관
//   - Preprocess(설정) : 세부 모드 설정이면 (사전 패스) 장마다 1단계 -> 교차점마다 1차 법선 -> (본 패스) GpuStep2Detail
//   - 데이터마다 RUN_PRESETS 의 설정을 차례로 : 설정마다 전처리 -> {데이터}_intl2_cov_{설정}.bmp + _cov_{설정}_fallback.bmp (폴백 화소 빨강) -> 평가
//   - 비교 방법 : 가우시안 R3/R4/R5 + (1-5) Whitaker 제약 평활 20/50/100 회 -> 렌더·평가
//   - 평가 : 원본 CT 를 가우시안 (반경 REF_R, sigma REF_SIGMA) 으로 평활 -> 화소마다 기준 법선과의 각
//            방법마다 {데이터}_intl2_err_{방법}.bmp (각도 지도) + eval_intl2.csv 한 줄 (데이터, 방법, 화소 수, 평균, 95%)
//            각도 지도 색 : 0° 파랑 -> 5° 하늘 -> 10° 초록 -> 15° 노랑 -> 20° 이상 빨강, 배경 검정
// (아래는 main_국제_v1 머리 주석)
// main_국제_v1_반복병합 : 데이터 3개마다 이진화 -> 교차점 목록 -> 전처리(장 단위, 2단계 반복) -> 공분산 렌더 1장 + 가우시안 평활 렌더 R 3개
// 출처 : binary 레포 base 브랜치 48c7389 의 main_v2 (base 끝 9cf93e5 의 main_v3 는 GpuRender 를 부르는데 exp4 cumian 에 없어서 v2 를 뼈대로 씀)
// 짝 : cumian_국제_v1_반복병합.cpp (.cu 로 바꿔서 빌드)
// 바뀐 것 (main_v2 대비)
//   - 2단계 반복 : ITER_MAX, EPS_DEG 추가. GpuStep2 에 넘김. 회차별 평균 변화각을 데이터마다 출력 ("별 이득 없는 회차" 를 보기 위함)
//   - 렌더 : GpuRender -> GpuRenderCov (exp4 이름). 카메라 계산을 Camera() 로 떼어 공분산·가우시안이 같은 시점을 씀
//   - 가우시안 평활 비교 : PrepGauss(R) + RenderG. R 마다 {데이터}_intl1_gauss_R{R}.bmp 저장
//   - v1 사진과의 비교(CompareBMP) 제거 : 반복이 들어가 v1 과 같을 이유가 없음
// (아래는 main_v2 머리 주석)
// main_v2 : 데이터 3개를 차례로 읽어 이진화 -> 교차점 목록 -> 전처리(장 단위) -> 렌더 -> 저장 -> v1 사진과 비교
// v1 (메모리) : 1·2단계를 z 한 장씩 돌리고, 2차 공분산은 띠 안 격자점만 저장 (띠 번호 표 + 띠 배열)
// v2 (교차점 재사용) : 교차점을 직선별 목록으로 한 번만 찾아 두고 1·2단계는 목록만 읽음. 결과는 v1 과 같아야 함
#define _CRT_SECURE_NO_WARNINGS 
#include <GL/glut.h>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/string_cast.hpp>

#include <vector>
#include <algorithm>
// 시간 측정등 고성능 함수
#include <chrono>
#include <math.h>   // (국제v2) sinf
#include <cuda_runtime.h>   // cudaMalloc 등 (커널은 cumian.cu)

#define WINDOW_WIDTH 1024
#define WINDOW_HEIGHT 1024
#define WIDTH   1024        // (2차_4차) 512 -> 1024 : 512 데이터 폭 전체가 화면에 들어오도록
#define HEIGHT  1024
const int BSIZE = 8;

//==================== (2차_4차) 데이터별 전역 파라미터 : 1 -> 2 -> 3 순서로 돈다 ====================
const int   FILE_COUNT = 3;
const char* FILE_NAME[FILE_COUNT] = { "bighead.den", "abdomen300.den", "output_HEAD_01" };
const int   FILE_TYPE[FILE_COUNT] = { 0, 1, 2 };            // 0 = unsigned char, 1 = unsigned short, 2 = signed short (모두 리틀 엔디언, 분석 로그로 확인)
const int   FILE_X[FILE_COUNT] = { 256, 512, 512 };
const int   FILE_Y[FILE_COUNT] = { 256, 512, 512 };
const int   FILE_Z[FILE_COUNT] = { 225, 300, 552 };      // 파일 크기 ÷ (512*512*2) 로 확인한 장 수
// 이진화 문턱 : 파일값 >= ISO_HU + HU_OFS 이면 안쪽
//  1 bighead : 8비트라 HU 아님 -> 원래 값 120 그대로 (연조직 봉우리 88 과 뼈 봉우리 165 사이)
//  2 abdomen : 파일값 = HU + 1024,  3 HEAD_01 : 파일값 = HU  (분석 로그 [B][E] 로 추정)
//  뼈 문턱 250 HU (250 / 300 / 350 비교 후 고정. 2·3 은 히스토그램에 뼈 봉우리가 없어 골짜기를 못 찾음)
const int   FILE_ISO_HU[FILE_COUNT] = { 120, 250, 250 };
const int   FILE_HU_OFS[FILE_COUNT] = { 0, 1024, 0 };
const char* OUT_NAME = "intl6_st3_ref2";   // 저장 이름 : 데이터번호_v2_slice_base.bmp
// (국제v1) REF_NAME 제거 : v1 사진 비교 안 함
// 시점 (파일별) : eye = at(볼륨 중심) + EYE_OFS, 화면 위쪽 = UP, 픽셀 하나 = PIXEL 칸
//  1 bighead : 기존 시점 그대로 (비교용)
//  2·3       : 정면 (몸 앞 = y 작은 쪽에서 +y 로 바라봄, 머리 = z 0 쪽이 화면 위)
const glm::vec3 FILE_EYE_OFS[FILE_COUNT] = { glm::vec3(-128, -128, -12), glm::vec3(0, -400, 0), glm::vec3(0, +400, 0) };
const glm::vec3 FILE_UP[FILE_COUNT] = { glm::vec3(0, 1, 0),         glm::vec3(0, 0, 1),   glm::vec3(0, 0, -1) };
const float     FILE_PIXEL[FILE_COUNT] = { 0.5f, 0.5f, 0.6f };   // 1024 x PIXEL = 화면 폭(칸). 3번은 552장이 들어오도록 0.6
int CUR = 0;                                                       // 지금 도는 데이터 번호 (MyInit 에서 채움)

// 지금 도는 데이터의 크기·문턱 (MyInit 에서 채움)
int VOLX, VOLY, VOLZ;
int BZ_COUNT, BY_COUNT, BX_COUNT;   // BSIZE로 나누되, 나머지 있음 +1
int ISO;


unsigned char MyTexture[HEIGHT][WIDTH][3];
unsigned char* vol = 0;   // [VOLZ][VOLY][VOLX] 를 한 줄로 : vol[(z * VOLY + y) * VOLX + x]


unsigned char* bM = 0;    // [BZ_COUNT][BY_COUNT][BX_COUNT] 를 한 줄로

using namespace std;


// 1단계 : 등방 PCA
const int   R_KER = 3;                  // 정육면체 창 반경
const float SIGMA = R_KER / 3.0f;       // 가우시안 폭 (3 sigma = R)
// 2단계 : 타원체 PCA (국제v1 : 반복)
const float SIGMA_N = 0.6f;             // 법선 방향 폭
const float SIGMA_T = 3.0f;             // 표면 방향 폭
const float SIGMA_T_SMALL = 2.0f;       // (국제v6) 양쪽으로 넘친 곳의 표면 방향 폭 [Claude 임시값]
// (base) 1차 법선을 못 믿는 곳은 구 커널 쪽으로 섞기 : 섞는 비율 = smoothstep(RHO_LO, RHO_HI, 1차 λ3/λ2)
const float SIGMA_R = 3.0f;             // 구 커널 폭 (3시그마 반경 9)
const float RHO_LO = 0.25f;             // 1차 λ3/λ2 가 이 이하면 눕힌 타원체 그대로
const float RHO_HI = 0.40f;             // 이 이상이면 구 커널
// (국제v1) 2단계 반복 : 매 회차 직전 결과로 n0·rho·혼합을 다시 정함
const int   ITER_MAX = 3;               // 최대 회차 [사용자 기억 : 3회쯤에서 이득이 없어짐]. 1 이면 국내 논문과 같아야 함
const float EPS_DEG = 0.0f;             // [미정 : 사용자 결정 필요] 변화각이 이보다 작으면 그 격자점은 멈춤. 0 = 조기 종료 없음 (회차별 로그를 보고 정할 것)
const int   ITER_CAP = 16;              // 로그 버퍼 크기 (ITER_MAX <= ITER_CAP)
// (국제v1) 비교 : 가우시안 평활 후 중앙차분 (반경 R, sigma = R/3)
const int   GAUSS_R[] = { 3, 4, 5 };    // [Claude 임시 : 논문 4.6절 범위 R = 2~5 안에서 3개] 바꿔도 됨
const int   GAUSS_COUNT = sizeof(GAUSS_R) / sizeof(GAUSS_R[0]);

// ==================== 국제v2 설정 ====================
// (0-2) 폴백 화소 표시 : 1 이면 _cov_fallback.bmp 를 추가로 저장하고 폴백 화소 수를 출력
const int   MARK_FALLBACK = 1;
// (1-4) 세부 모드 설정표 : 0 = 세부 끔 (국제_v1 과 같은 반복 3회), 1~3 = 세부 모드
//   [사용자 결정] 셋 다 비교하되, 이전 값 (3번) 을 기준으로 먼저 확인 -> 기본 RUN_PRESETS = { 0, 3 }
//   1 = ① 균형형  τ 20°, 문턱 2~6°, 폴백 0.4~0.7  (합성 : 모든 형상 손해 ≤ 0.19°, 요철 λ16 13.1 -> 7.8°, 원기둥 r2 95% 14.8°)
//   2 = ② 요철 우선 τ 10°, 문턱 2~6°, 폴백 0.4~0.7  (합성 : 요철 λ16 7.5°, 원기둥 r2 95% 22°)
//   3 = ③ 이전 값  τ 10°, 문턱 3~8°, 폴백 0.3~0.6  (합성 : 요철 λ16 6.6°, 원기둥 r2 95% 81°)
// (국제v3) shape : 0 = 기존, 1 = Q·D (K_Step2Shape), 2 = 통째 (K_Step2Cov), 3 = 면 위·게이트 (K_Step2Face, 국제v6. 이때 gate 칸 = mode : 1 면 위, 2 게이트, 3 둘 다).  gate (국제v4) : 0 늘 섞기, 1 = q, 2 = c, 3 섞기 없음, 4 = 1회차에만 (국제v5).  stMax : 표면 방향 폭 상한 (SIGMA_T 와 같으면 D 꺼짐)
struct DetailPreset { const char* name; int detail; float tauDeg; int bilIter; float fbLo, fbHi, gLo, gHi; int shape; int gate; float stMax; };
const DetailPreset PRESET[14] = {
	{ "it3", 0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f },
	{ "d1",  1, 20.0f, 1, 0.4f, 0.7f, 2.0f, 6.0f },
	{ "d2",  1, 10.0f, 1, 0.4f, 0.7f, 2.0f, 6.0f },
	{ "d3",  1, 10.0f, 1, 0.3f, 0.6f, 3.0f, 8.0f },
	{ "q",   0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 1, 1, SIGMA_T },   // (국제v3) 4 : Q 만
	{ "d",   0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 1, 0, 8.0f },      // (국제v3) 5 : D 만
	{ "qd",  0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 1, 1, 8.0f },      // (국제v3) 6 : Q + D
	{ "cov", 0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 2, 0, 0.0f },      // (국제v3) 7 : 통째 (공분산 모양 그대로)
	{ "c",   0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 1, 2, SIGMA_T },   // (국제v4) 8 : c 로 판이라 본 곳만 섞기
	{ "nb",  0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 1, 3, SIGMA_T },   // (국제v4) 9 : 섞기 없음
	{ "r1",  0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 1, 4, SIGMA_T },   // (국제v5) 10 : 1회차에만 섞기
	{ "pl",  0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 3, 1, SIGMA_T },   // (국제v6) 11 : 면 위 기준점만
	{ "gt",  0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 3, 2, SIGMA_T },   // (국제v6) 12 : 양쪽 넘침 게이트만
	{ "pg",  0,  0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 3, 3, SIGMA_T },   // (국제v6) 13 : 둘 다 (최종안)
};
const int RUN_PRESETS[] = { 9 };   // (국제v6) 섞기 없음 / 면 위만 / 게이트만 / 둘 다. 뺄 것은 여기서 지우면 됨
const int RUN_FILES = 3;                // (국제v3) 1 = bighead 만, 3 = 데이터 3개 모두
const int RUN_WHIT = 0;                 // (국제v3) 1 = Whitaker 비교도 돌림
const int RUN_COUNT = sizeof(RUN_PRESETS) / sizeof(RUN_PRESETS[0]);
// (1-5) Whitaker 제약 평활 : 평균 곡률 흐름 [사용자 결정], 반복 횟수 여러 값 비교 [사용자 결정]
const int   WHIT_ITERS[] = { 20, 50, 100 };   // 누적으로 돌며 각 횟수에서 렌더·평가
const int   WHIT_COUNT = sizeof(WHIT_ITERS) / sizeof(WHIT_ITERS[0]);
const float WHIT_DT = 0.0625f;                 // [Claude 임시] 명시적 계산 안정 조건 (1/6 미만) 안쪽 값
// (0-1) 정량 평가 : 1 이면 원본 CT 기준 각도 평가 [사용자 결정 : 약한 평활 후 중앙차분]
const int   EVAL_REF = 1;
const int   REF_R = 6;                  // 기준 평활 반경 (3 sigma)
const float REF_SIGMA = 2.0f;           // 기준 평활 폭 [사용자 결정 : sigma = 1]
const float REF_MIN = 1e-3f;            // 기준 그래디언트 길이가 이 이하면 평가에서 뺌 (사실상 0 인 곳만)

// GPU 메모리
unsigned char* d_vol = 0;   // 이진 볼륨
unsigned char* d_bM = 0;    // 블록 최대값
unsigned char* d_img = 0;   // 렌더 결과 RGB
// (v1) 장 버퍼 : z 한 장(VOLX * VOLY 격자점)짜리. 장마다 0 으로 비우고 다시 씀
float* d_Aslice = 0;        // 1차 공분산 6성분 (xx, yy, zz, xy, xz, yz), 한 장, 띠 밖 = 0
float* d_Bslice = 0;        // 2차 공분산 6성분, 한 장, 띠 밖 = 0
float* Bslice = 0;          // d_Bslice 를 CPU 로 꺼내 띠를 고르는 자리 (한 장)
// (v1) 띠만 저장 : 렌더가 쓰는 최종 결과
int* d_idx = 0;             // 격자점마다 띠 번호 (띠 밖 = -1), 볼륨 전체
float* d_P = 0;             // 띠 안 격자점의 2차 공분산 6성분만 차곡차곡 : d_P[띠 번호 * 6 + k]
int M_BAND = 0;             // 띠 안 격자점 개수
// (v2) 직선별 교차점 목록 : 전처리 동안만 씀
int* d_lineStart = 0;       // 직선마다 목록 시작 자리 (직선 개수 + 1 칸, 마지막 칸 = 교차점 총수)
short* d_linePos = 0;       // 모든 직선의 교차점 위치 i 를 이어 붙인 배열
int N_LINES = 0;            // 직선 개수 = Y*Z + Z*X + X*Y
int N_CROSS = 0;            // 교차점 총수
// (국제v1) 반복 로그 : stat[2*it] = 변화각 합(도), stat[2*it+1] = 격자점 수
float* d_stat = 0;
// (국제v1) 가우시안 평활 : 실수 볼륨 두 장 (축마다 번갈아 씀). 가우시안 렌더 동안만 있음
float* d_g1 = 0;
float* d_g2 = 0;
// (국제v2)
int* d_fbCount = 0;         // (0-2) 폴백 화소 수
float* refHost = 0;         // (0-1) 이진화 전 원본 값 (CPU, float)
float* d_ref = 0;           // (0-1) 평활한 원본 (GPU)
float* d_ang = 0;           // (0-1) 화소마다 각도
float* d_pointN = 0;        // (1-4) 교차점마다 1차 법선 (전처리 중에만)
float* d_Aprev = 0;         // (1-4) 사전 패스의 직전 장 1차 공분산

// cumian_국제_v1_반복병합 의 창구 함수
void GpuSetDim(int volx, int voly, int volz, int byCount, int bxCount);   // (2차_4차) 볼륨 크기를 GPU 상수로
void GpuLineCount(const unsigned char* d_vol, int* d_lineCount, int nLines);                   // (v2) 직선마다 교차점 개수
void GpuLineFill(const unsigned char* d_vol, const int* d_lineStart, short* d_linePos, int nLines);   // (v2) 직선마다 교차점 위치
void GpuStep1(const int* d_lineStart, const short* d_linePos, float* d_Aslice, int z, int R, float sigma);   // 1단계 (z 한 장)
void GpuStep2(const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg, float* d_stat);   // 2단계 (z 한 장, 국제v1 : 반복)
void GpuRenderCov(const unsigned char* d_vol, const unsigned char* d_bM, const int* d_idx, const float* d_cov, unsigned char* d_img,
	const float* e, const float* u, const float* v, const float* w, float pix, int markFallback, int* d_fbCount);   // 렌더 : 제안 (국제v2 : 폴백 표시)
void GpuPointNormal(const int* d_lineStart, const short* d_linePos, const float* d_Aprev, const float* d_Acur, int z, float* d_pointN);   // (1-4)
void GpuStep2Detail(const int* d_lineStart, const short* d_linePos, const float* d_pointN, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg,
	float tau2, int bilIter, float fbLo, float fbHi, float gLo, float gHi, float* d_stat, int iterCap);                       // (1-4)
void GpuStep2Shape(const unsigned char* d_vol, const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg, int gate, float stMax, float* d_stat, int iterCap);   // (국제v3) Q, D, (국제v4) c
void GpuStep2Face(const unsigned char* d_vol, const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	int R1, float sigma1, float sn, float st, float stSmall, int iterMax, float epsDeg, int mode, float* d_stat, int iterCap);   // (국제v6)
void GpuStep2Cov(const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, int iterMax, float epsDeg, float* d_stat);                                 // (국제v3) 통째
void GpuEvalCov(const unsigned char* d_vol, const unsigned char* d_bM, const int* d_idx, const float* d_cov, const float* d_ref, float refMin, float* d_ang,
	const float* e, const float* u, const float* v, const float* w, float pix);                // (0-1)
void GpuEvalG(const unsigned char* d_vol, const unsigned char* d_bM, const float* d_g, const float* d_ref, float refMin, float* d_ang,
	const float* e, const float* u, const float* v, const float* w, float pix);                // (0-1)
void GpuEvalCD(const unsigned char* d_vol, const unsigned char* d_bM, const float* d_ref, float refMin, float* d_ang,
	const float* e, const float* u, const float* v, const float* w, float pix);                // (0-1)
void GpuInitPhi(const unsigned char* d_vol, float* d_phi, size_t n);                           // (1-5)
void GpuWhitStep(const float* d_p, float* d_q, const unsigned char* d_vol, float dt, size_t n);   // (1-5)
void GpuToFloat(const unsigned char* d_vol, float* d_g, size_t n);                             // (국제v1) 이진 -> 실수 볼륨
void GpuBlur1D(const float* d_src, float* d_dst, int axis, int R, float sigma, size_t n);     // (국제v1) 한 축 가우시안
void GpuRenderG(const unsigned char* d_vol, const unsigned char* d_bM, const float* d_g, unsigned char* d_img,
	const float* e, const float* u, const float* v, const float* w, float pix);                // 렌더 : 평활 볼륨 중앙차분 (비교)

//가벼운 함수----------------------------------------------------------
// (2차_4차) 파일 f 를 한 장(z)씩 읽으면서 바로 문턱 처리 -> vol 에는 0/1 unsigned char 만 저장
void FileRead(int f)
{
	std::ifstream myfile;
	myfile.open(FILE_NAME[f], std::ios::in | std::ios::binary);
	if (!myfile.is_open()) {
		std::cout << "file error : " << FILE_NAME[f] << std::endl;
	}
	int bytes = (FILE_TYPE[f] == 0) ? 1 : 2;
	size_t nSlice = (size_t)VOLX * VOLY;
	std::vector<unsigned char> buf(nSlice * bytes);   // 한 장 버퍼 (512*512*2 = 0.5MB)
	long long total = 0;
	for (int z = 0; z < VOLZ; z++) {
		myfile.read((char*)buf.data(), nSlice * bytes);
		total += myfile.gcount();
		for (size_t k = 0; k < nSlice; k++) {   // 파일별 캐스팅
			int d;
			if (FILE_TYPE[f] == 0)      d = buf[k];
			else if (FILE_TYPE[f] == 1) d = ((unsigned short*)buf.data())[k];
			else                        d = ((short*)buf.data())[k];
			vol[z * nSlice + k] = (d >= ISO);
			if (refHost) refHost[(size_t)z * nSlice + k] = (float)d;   // (국제v2 0-1) 원본 값 보관
		}
	}
	std::cout << "  읽은 바이트 " << total << " / 필요 " << (long long)nSlice * VOLZ * bytes << std::endl;   // [로그]
	myfile.close();
}

void GenBlocks() { //수정A-2: 29, 32, 32에서 각각 B~_COUNT
	for (int bz = 0; bz < BZ_COUNT; bz++) // BZ = 28
		for (int by = 0; by < BY_COUNT; by++)
			for (int bx = 0; bx < BX_COUNT; bx++) { // 각 블록에 대해서
				unsigned char max_value = 0;
				// 최대값을 추출해서 //(개선+; 경계값 추가)
				for (int z = bz * BSIZE; z <= __min(bz * BSIZE + BSIZE, VOLZ - 1); z++) { // 28*8 = for 224      z<232      vol[226]
					for (int y = by * BSIZE; y <= __min(by * BSIZE + BSIZE, VOLY - 1); y++) {
						for (int x = bx * BSIZE; x <= __min(bx * BSIZE + BSIZE, VOLX - 1); x++) { //bx=31, 31*8=248~256
							max_value = __max(vol[((size_t)z * VOLY + y) * VOLX + x], max_value);
						}
					}
				}
				// 저장한다.
				bM[((size_t)bz * BY_COUNT + by) * BX_COUNT + bx] = max_value;
			}
}

// 사진 저장 (BMP)
void SaveBMP(const char* filename) {
	int pad = (4 - (WIDTH * 3) % 4) % 4;
	int dataSize = (WIDTH * 3 + pad) * HEIGHT;
	int fileSize = 54 + dataSize;
	unsigned char header[54] = { 0 };
	header[0] = 'B'; header[1] = 'M';
	header[2] = fileSize; header[3] = fileSize >> 8;
	header[4] = fileSize >> 16; header[5] = fileSize >> 24;
	header[10] = 54; header[14] = 40;
	header[18] = WIDTH; header[19] = WIDTH >> 8;
	header[20] = WIDTH >> 16; header[21] = WIDTH >> 24;
	header[22] = HEIGHT; header[23] = HEIGHT >> 8;
	header[24] = HEIGHT >> 16; header[25] = HEIGHT >> 24;
	header[26] = 1; header[28] = 24;
	header[34] = dataSize; header[35] = dataSize >> 8;
	header[36] = dataSize >> 16; header[37] = dataSize >> 24;

	std::ofstream f(filename, std::ios::out | std::ios::binary);
	if (!f.is_open()) { std::cout << "save error : " << filename << std::endl; return; }
	f.write((char*)header, 54);
	unsigned char padding[3] = { 0, 0, 0 };
	for (int y = 0; y < HEIGHT; y++) {
		for (int x = 0; x < WIDTH; x++) {
			unsigned char bgr[3] = { MyTexture[y][x][2], MyTexture[y][x][1], MyTexture[y][x][0] };
			f.write((char*)bgr, 3);
		}
		f.write((char*)padding, pad);
	}
	f.close();
	std::cout << "saved : " << filename << std::endl;
}

// CUDA 에러가 있으면 출력
void CudaCheck(cudaError_t err, const char* what) {
	if (err != cudaSuccess) std::cout << "[CUDA 에러] " << what << " : " << cudaGetErrorString(err) << std::endl;
}

// (국제v1) 시점 계산 : 공분산·가우시안 렌더가 같은 시점을 쓰도록 떼어냄 (계산은 main_v2 Render 와 같음)
void Camera(float e3[3], float u3[3], float v3[3], float w3[3]) {
	glm::vec3 at(VOLX / 2, VOLY / 2, VOLZ / 2);   // (2차_4차) 볼륨 중심. bighead 는 기존과 같은 (128, 128, 112)
	glm::vec3 eye = at + FILE_EYE_OFS[CUR];         // bighead 는 기존과 같은 (0, 0, 100)
	glm::vec3 up = FILE_UP[CUR];
	cout << glm::to_string(eye) << endl;

	glm::vec3 w = glm::normalize(at - eye);
	glm::vec3 u = glm::normalize(glm::cross(up, w));
	glm::vec3 v = glm::normalize(glm::cross(w, u));
	e3[0] = eye.x; e3[1] = eye.y; e3[2] = eye.z;
	u3[0] = u.x;   u3[1] = u.y;   u3[2] = u.z;
	v3[0] = v.x;   v3[1] = v.y;   v3[2] = v.z;
	w3[0] = w.x;   w3[1] = w.y;   w3[2] = w.z;
}

// 렌더 결과를 CPU 로 꺼내 창 텍스처로 (렌더 커널 실행 뒤에 부름)
void FetchImage(std::chrono::high_resolution_clock::time_point start) {
	int nPix = WIDTH * HEIGHT;
	CudaCheck(cudaGetLastError(), "렌더 실행");
	CudaCheck(cudaDeviceSynchronize(), "렌더 수행");
	CudaCheck(cudaMemcpy(&MyTexture[0][0][0], d_img, nPix * 3, cudaMemcpyDeviceToHost), "이미지 복사");
	auto end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
	std::cout << "실행 시간: " << duration.count() * 0.001f << " ms" << std::endl;
	glTexImage2D(GL_TEXTURE_2D, 0, 3, WIDTH, HEIGHT, 0, GL_RGB,
		GL_UNSIGNED_BYTE, &MyTexture[0][0][0]);
}

// (v1) 띠 배열 d_idx + d_P 로 렌더 (제안 : 공분산 보간)
void RenderCov() {
	float e3[3], u3[3], v3[3], w3[3];
	Camera(e3, u3, v3, w3);
	auto start = std::chrono::high_resolution_clock::now();
	GpuRenderCov(d_vol, d_bM, d_idx, d_P, d_img, e3, u3, v3, w3, FILE_PIXEL[CUR], 0, d_fbCount);
	FetchImage(start);
}

// (국제v2 0-2) 폴백 화소를 빨강으로 칠한 렌더 + 폴백 화소 수
void RenderCovFallback() {
	float e3[3], u3[3], v3[3], w3[3];
	Camera(e3, u3, v3, w3);
	CudaCheck(cudaMemset(d_fbCount, 0, sizeof(int)), "폴백 수 초기화");
	auto start = std::chrono::high_resolution_clock::now();
	GpuRenderCov(d_vol, d_bM, d_idx, d_P, d_img, e3, u3, v3, w3, FILE_PIXEL[CUR], 1, d_fbCount);
	FetchImage(start);
	int fb = 0;
	CudaCheck(cudaMemcpy(&fb, d_fbCount, sizeof(int), cudaMemcpyDeviceToHost), "폴백 수 복사");
	printf("  [0-2] 폴백 화소 %d 개 (화면 %d 화소 중 %.3f %%)\n", fb, WIDTH * HEIGHT, 100.0 * fb / (WIDTH * HEIGHT));   // [로그]
}

// (국제v2 0-1) 기준 볼륨 : 원본 -> 가우시안 (REF_R, REF_SIGMA). d_g1 을 임시로 씀
void PrepRef() {
	size_t nVox = (size_t)VOLX * VOLY * VOLZ;
	CudaCheck(cudaMemcpy(d_g1, refHost, nVox * sizeof(float), cudaMemcpyHostToDevice), "원본 복사");
	GpuBlur1D(d_g1, d_ref, 0, REF_R, REF_SIGMA, nVox);
	GpuBlur1D(d_ref, d_g1, 1, REF_R, REF_SIGMA, nVox);
	GpuBlur1D(d_g1, d_ref, 2, REF_R, REF_SIGMA, nVox);
	CudaCheck(cudaGetLastError(), "기준 평활 실행");
	CudaCheck(cudaDeviceSynchronize(), "기준 평활 수행");
}

// (국제v2 0-1) 각도 -> 색 (0 파랑, 5 하늘, 10 초록, 15 노랑, 20 이상 빨강)
void AngColor(float a, unsigned char c[3]) {
	if (a < 0) { c[0] = c[1] = c[2] = 0; return; }
	const float K[5][3] = { {0,0,255}, {0,200,255}, {0,200,0}, {255,230,0}, {255,0,0} };
	float t = a / 5.0f;
	if (t >= 4) { c[0] = 255; c[1] = 0; c[2] = 0; return; }
	int i = (int)t; float f = t - i;
	for (int k = 0; k < 3; k++) c[k] = (unsigned char)(K[i][k] * (1 - f) + K[i + 1][k] * f);
}

// (국제v2 0-1) d_ang 를 받아 평균·95% 출력, 각도 지도 저장, csv 한 줄
void EvalReport(int f, const char* method) {
	int nPix = WIDTH * HEIGHT;
	std::vector<float> ang(nPix);
	CudaCheck(cudaDeviceSynchronize(), "평가 수행");
	CudaCheck(cudaMemcpy(ang.data(), d_ang, nPix * sizeof(float), cudaMemcpyDeviceToHost), "각도 복사");
	std::vector<float> v;
	double sum = 0;
	for (int i = 0; i < nPix; i++) if (ang[i] >= 0) { v.push_back(ang[i]); sum += ang[i]; }
	float mean = v.empty() ? 0 : (float)(sum / v.size()), p95 = 0;
	if (!v.empty()) { std::sort(v.begin(), v.end()); p95 = v[(size_t)(v.size() * 0.95)]; }
	printf("  [0-1] %-10s : 평가 화소 %zu 개, 평균 %.3f 도, 95%% %.3f 도\n", method, v.size(), mean, p95);   // [로그]
	for (int y = 0; y < HEIGHT; y++) for (int x = 0; x < WIDTH; x++) AngColor(ang[y * WIDTH + x], MyTexture[y][x]);
	char name[256];
	snprintf(name, sizeof(name), "%d_%s_err_%s.bmp", f + 1, OUT_NAME, method);
	SaveBMP(name);
	FILE* fp = fopen("eval_intl6_st3_ref2.csv", "a");
	if (fp) { fprintf(fp, "%d,%s,%zu,%.4f,%.4f\n", f + 1, method, v.size(), mean, p95); fclose(fp); }
}
void EvalCov(int f, const char* presetName) {
	float e3[3], u3[3], v3[3], w3[3]; Camera(e3, u3, v3, w3);
	GpuEvalCov(d_vol, d_bM, d_idx, d_P, d_ref, REF_MIN, d_ang, e3, u3, v3, w3, FILE_PIXEL[CUR]);
	CudaCheck(cudaGetLastError(), "평가 실행");
	char name[32]; snprintf(name, sizeof(name), "cov_%s", presetName);
	EvalReport(f, name);
}
// (1-5) Whitaker 평가 (렌더·평가는 가우시안과 같은 경로 : 이진 표면 위치에서 phi 의 중앙차분)
void EvalWhit(int f, const float* d_phi, int it) {
	float e3[3], u3[3], v3[3], w3[3]; Camera(e3, u3, v3, w3);
	GpuEvalG(d_vol, d_bM, d_phi, d_ref, REF_MIN, d_ang, e3, u3, v3, w3, FILE_PIXEL[CUR]);
	CudaCheck(cudaGetLastError(), "평가 실행");
	char name[32]; snprintf(name, sizeof(name), "whit%d", it);
	EvalReport(f, name);
}
// (1-5) 띠 배열 해제 (설정마다 전처리를 다시 하므로)
void FreeBand() {
	if (d_idx) CudaCheck(cudaFree(d_idx), "d_idx 해제");
	if (d_P) CudaCheck(cudaFree(d_P), "d_P 해제");
	d_idx = 0; d_P = 0;
}
void EvalCD(int f) {
	float e3[3], u3[3], v3[3], w3[3]; Camera(e3, u3, v3, w3);
	GpuEvalCD(d_vol, d_bM, d_ref, REF_MIN, d_ang, e3, u3, v3, w3, FILE_PIXEL[CUR]);
	CudaCheck(cudaGetLastError(), "평가 실행");
	EvalReport(f, "cd_binary");
}
void EvalG(int f, const float* d_g, int R) {
	float e3[3], u3[3], v3[3], w3[3]; Camera(e3, u3, v3, w3);
	GpuEvalG(d_vol, d_bM, d_g, d_ref, REF_MIN, d_ang, e3, u3, v3, w3, FILE_PIXEL[CUR]);
	CudaCheck(cudaGetLastError(), "평가 실행");
	char name[32]; snprintf(name, sizeof(name), "gauss_R%d", R);
	EvalReport(f, name);
}

// (국제v1) 평활 볼륨 d_g 로 렌더 (비교 : 가우시안 평활 + 중앙차분, 표면 위치는 이진 볼륨 그대로)
void RenderG(const float* d_g) {
	float e3[3], u3[3], v3[3], w3[3];
	Camera(e3, u3, v3, w3);
	auto start = std::chrono::high_resolution_clock::now();
	GpuRenderG(d_vol, d_bM, d_g, d_img, e3, u3, v3, w3, FILE_PIXEL[CUR]);
	FetchImage(start);
}

// (국제v1) 가우시안 평활 볼륨 만들기 : 이진 -> 실수 -> x, y, z 축 차례로 평활. 결과가 든 버퍼를 돌려줌 (d_g1, d_g2 는 미리 할당)
const float* PrepGauss(int R) {
	size_t nVox = (size_t)VOLX * VOLY * VOLZ;
	float sigma = R / 3.0f;
	auto t0 = std::chrono::high_resolution_clock::now();
	GpuToFloat(d_vol, d_g1, nVox);
	GpuBlur1D(d_g1, d_g2, 0, R, sigma, nVox);
	GpuBlur1D(d_g2, d_g1, 1, R, sigma, nVox);
	GpuBlur1D(d_g1, d_g2, 2, R, sigma, nVox);
	CudaCheck(cudaGetLastError(), "가우시안 실행");
	CudaCheck(cudaDeviceSynchronize(), "가우시안 수행");
	auto t1 = std::chrono::high_resolution_clock::now();
	printf("  가우시안 평활 R = %d (sigma %.2f) : %.1f ms\n", R, sigma,
		std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() * 0.001);   // [로그]
	return d_g2;
}

// (v2) 교차점 목록 만들기 : 직선마다 개수 세기 (GPU) -> 시작 자리 = 앞 직선들 개수의 누적합 (CPU) -> 위치 적기 (GPU)
//  직선 번호 순서 = 축 0(x) 직선 Y*Z 개 -> 축 1(y) 직선 Z*X 개 -> 축 2(z) 직선 X*Y 개
void BuildLines() {
	N_LINES = VOLY * VOLZ + VOLZ * VOLX + VOLX * VOLY;

	// 1) 직선마다 교차점 개수 (GPU)
	int* d_lineCount = 0;
	CudaCheck(cudaMalloc(&d_lineCount, (size_t)N_LINES * sizeof(int)), "d_lineCount 할당");
	GpuLineCount(d_vol, d_lineCount, N_LINES);
	CudaCheck(cudaGetLastError(), "목록 개수 실행");
	std::vector<int> lineCount(N_LINES);
	CudaCheck(cudaMemcpy(lineCount.data(), d_lineCount, (size_t)N_LINES * sizeof(int), cudaMemcpyDeviceToHost), "개수 복사");
	CudaCheck(cudaFree(d_lineCount), "d_lineCount 해제");

	// 2) 시작 자리 = 누적합 (CPU) : lineStart[0] = 0, lineStart[k + 1] = lineStart[k] + lineCount[k]
	std::vector<int> lineStart(N_LINES + 1);
	lineStart[0] = 0;
	for (int k = 0; k < N_LINES; k++)
		lineStart[k + 1] = lineStart[k] + lineCount[k];
	N_CROSS = lineStart[N_LINES];

	// 3) 위치 적기 (GPU)
	CudaCheck(cudaMalloc(&d_lineStart, (size_t)(N_LINES + 1) * sizeof(int)), "d_lineStart 할당");
	CudaCheck(cudaMemcpy(d_lineStart, lineStart.data(), (size_t)(N_LINES + 1) * sizeof(int), cudaMemcpyHostToDevice), "시작 자리 복사");
	CudaCheck(cudaMalloc(&d_linePos, (size_t)N_CROSS * sizeof(short) + 2), "d_linePos 할당");   // +2 : 교차점 0개여도 할당되도록
	GpuLineFill(d_vol, d_lineStart, d_linePos, N_LINES);
	CudaCheck(cudaGetLastError(), "목록 위치 실행");
	CudaCheck(cudaDeviceSynchronize(), "목록 완료");
}

// (v1) 전처리 : z 한 장씩 1단계 -> 2단계 -> 그 장의 띠만 골라 이어 붙이기
//  장 z 에서 2단계가 1차 공분산을 읽는 곳은 "자기 격자점" 하나뿐 (이웃은 이진 볼륨에서 읽음)
//  -> 1차 공분산은 그 장 것만 있으면 된다 = 장 버퍼 하나로 충분
//  띠 번호는 z 순서, 장 안에서는 (y, x) 순서로 0, 1, 2, ... (= 볼륨 전체 격자점 번호 순서)
void Preprocess(int preset) {
	const DetailPreset& P = PRESET[preset];
	printf("  [설정 %s] 세부 %s", P.name, P.detail ? "켬" : "끔");   // [로그]
	if (P.detail) printf(" : tau %.0f도, 양방향 %d회, 폴백 %.2f~%.2f, 문턱 %.0f~%.0f도", P.tauDeg, P.bilIter, P.fbLo, P.fbHi, P.gLo, P.gHi);
	printf("\n");
	int nSlice = VOLX * VOLY;                  // 한 장의 격자점 수
	size_t nVox = (size_t)nSlice * VOLZ;       // 볼륨 전체 격자점 수
	size_t sliceBytes = (size_t)nSlice * 6 * sizeof(float);

	int* idx = (int*)malloc(nVox * sizeof(int));   // 띠 번호 표 (CPU 에서 채운 뒤 GPU 로)
	std::vector<float> band;                       // 띠 배열 (CPU 에서 이어 붙인 뒤 GPU 로)
	M_BAND = 0;

	// (국제v1) 반복 로그 비우기
	CudaCheck(cudaMemset(d_stat, 0, (2 * ITER_CAP + 4) * sizeof(float)), "로그 초기화");

	auto preStart = std::chrono::high_resolution_clock::now();
	BuildLines();   // (v2) 교차점 목록 (전처리 시간에 포함)
	auto lineEnd = std::chrono::high_resolution_clock::now();

	// (국제v2 1-4) 사전 패스 : 장마다 1단계 -> 양 끝이 장 z-1, z 인 교차점의 1차 법선 채우기
	if (P.detail) {
		CudaCheck(cudaMalloc(&d_pointN, (size_t)N_CROSS * 3 * sizeof(float) + 12), "d_pointN 할당");
		CudaCheck(cudaMemset(d_pointN, 0, (size_t)N_CROSS * 3 * sizeof(float) + 12), "d_pointN 초기화");
		CudaCheck(cudaMalloc(&d_Aprev, sliceBytes), "d_Aprev 할당");
		CudaCheck(cudaMemset(d_Aprev, 0, sliceBytes), "d_Aprev 초기화");
		for (int z = 0; z < VOLZ; z++) {
			CudaCheck(cudaMemset(d_Aslice, 0, sliceBytes), "A 장 초기화");
			GpuStep1(d_lineStart, d_linePos, d_Aslice, z, R_KER, SIGMA);
			GpuPointNormal(d_lineStart, d_linePos, d_Aprev, d_Aslice, z, d_pointN);
			CudaCheck(cudaGetLastError(), "교차점 법선 실행");
			CudaCheck(cudaMemcpy(d_Aprev, d_Aslice, sliceBytes, cudaMemcpyDeviceToDevice), "장 넘기기");
		}
		printf("  [1-4] 교차점 1차 법선 : %d 개, %.1f MB (전처리 중에만)\n", N_CROSS, (double)N_CROSS * 3 * sizeof(float) / (1024 * 1024));   // [로그]
	}
	float tau2 = sinf(P.tauDeg * 3.14159265f / 180.0f);
	tau2 = tau2 * tau2;

	for (int z = 0; z < VOLZ; z++) {
		// 장 버퍼 비우기 : 기존의 "볼륨 전체를 0 으로 초기화" 와 같은 역할 (띠 밖 = 0)
		CudaCheck(cudaMemset(d_Aslice, 0, sliceBytes), "A 장 초기화");
		CudaCheck(cudaMemset(d_Bslice, 0, sliceBytes), "B 장 초기화");

		// 1단계 -> 2단계 (같은 장)
		GpuStep1(d_lineStart, d_linePos, d_Aslice, z, R_KER, SIGMA);
		CudaCheck(cudaGetLastError(), "1단계 실행");
		if (P.detail)   // (국제v2 1-4)
			GpuStep2Detail(d_lineStart, d_linePos, d_pointN, d_Aslice, d_Bslice, z, SIGMA_N, SIGMA_T, SIGMA_R, RHO_LO, RHO_HI, ITER_MAX, EPS_DEG,
				tau2, P.bilIter, P.fbLo, P.fbHi, P.gLo, P.gHi, d_stat, ITER_CAP);
		else if (P.shape == 1)   // (국제v3) Q, D
			GpuStep2Shape(d_vol, d_lineStart, d_linePos, d_Aslice, d_Bslice, z, SIGMA_N, SIGMA_T, SIGMA_R, RHO_LO, RHO_HI, ITER_MAX, EPS_DEG, P.gate, P.stMax, d_stat, ITER_CAP);
		else if (P.shape == 3)   // (국제v6) 면 위 기준점, 게이트
			GpuStep2Face(d_vol, d_lineStart, d_linePos, d_Aslice, d_Bslice, z, R_KER, SIGMA, SIGMA_N, SIGMA_T, SIGMA_T_SMALL, ITER_MAX, EPS_DEG, P.gate, d_stat, ITER_CAP);
		else if (P.shape == 2)   // (국제v3) 통째
			GpuStep2Cov(d_lineStart, d_linePos, d_Aslice, d_Bslice, z, SIGMA_N, SIGMA_T, ITER_MAX, EPS_DEG, d_stat);
		else
			GpuStep2(d_lineStart, d_linePos, d_Aslice, d_Bslice, z, SIGMA_N, SIGMA_T, SIGMA_R, RHO_LO, RHO_HI, ITER_MAX, EPS_DEG, d_stat);
		CudaCheck(cudaGetLastError(), "2단계 실행");

		// 그 장의 2차 공분산을 CPU 로 (cudaMemcpy 는 앞의 커널이 끝날 때까지 기다림)
		CudaCheck(cudaMemcpy(Bslice, d_Bslice, sliceBytes, cudaMemcpyDeviceToHost), "B 장 복사");

		// 띠 고르기 : 6성분 중 하나라도 0 이 아니면 띠 안 (렌더가 "전부 0 이면 건너뜀" 으로 보는 조건과 같음)
		for (int k = 0; k < nSlice; k++) {
			const float* c = Bslice + (size_t)k * 6;
			int nonzero = 0;
			for (int m = 0; m < 6; m++)
				if (c[m] != 0.0f) nonzero = 1;

			size_t i = (size_t)z * nSlice + k;     // 볼륨 전체 격자점 번호
			if (nonzero == 1) {
				idx[i] = M_BAND;
				M_BAND++;
				for (int m = 0; m < 6; m++) band.push_back(c[m]);   // 6성분을 그대로 복사
			}
			else idx[i] = -1;
		}

		if (z % 50 == 0) std::cout << "  전처리 z = " << z << " / " << VOLZ << std::endl;   // [로그]
	}
	auto preEnd = std::chrono::high_resolution_clock::now();
	std::cout << "전처리 (교차점 목록 + 1단계 + 2단계 + 띠 고르기, 장 단위) : "
		<< std::chrono::duration_cast<std::chrono::milliseconds>(preEnd - preStart).count() << " ms"
		<< "  (그중 교차점 목록 " << std::chrono::duration_cast<std::chrono::milliseconds>(lineEnd - preStart).count() << " ms)" << std::endl;   // [로그]

	// (국제v1) 회차별 평균 변화각 : 회차 it 에서 n0 -> 이번 결과 법선이 돈 각의 평균. 작아지는 회차 = 이득이 없어지는 회차
	float stat[2 * ITER_CAP + 4];
	CudaCheck(cudaMemcpy(stat, d_stat, (2 * ITER_CAP + 4) * sizeof(float), cudaMemcpyDeviceToHost), "로그 복사");
	for (int it = 0; it < ITER_MAX; it++) {
		float n = stat[2 * it + 1];
		printf("  [반복] 회차 %d : 격자점 %.0f 개, 평균 변화각 %.4f 도\n", it + 1, n, n > 0 ? stat[2 * it] / n : 0.0f);   // [로그]
	}
	if (P.shape == 1) {   // (국제v3) Q, D 가 실제로 작동한 격자점 수
		printf("  [판별] 잰 격자점 %.0f 개, 그중 섞기를 끈 것 %.0f 개\n", stat[2 * ITER_CAP], stat[2 * ITER_CAP + 1]);   // [로그]
		printf("  [D] 폭이 넓어진 격자점 %.0f 개\n", stat[2 * ITER_CAP + 2]);   // [로그]
	}
	if (P.shape == 3 && (P.gate & 2)) {   // (국제v6)
		float g0 = stat[2 * ITER_CAP], g1 = stat[2 * ITER_CAP + 1];
		printf("  [게이트] 잰 격자점 %.0f 개, 켜진 것 %.0f 개 (%.1f %%)\n", g0, g1, g0 > 0 ? 100.0f * g1 / g0 : 0.0f);   // [로그]
	}
	if (P.detail) {   // (국제v2 1-4) 문턱 비율
		float g0 = stat[2 * ITER_CAP], g1 = stat[2 * ITER_CAP + 1], g2 = stat[2 * ITER_CAP + 2], gt = g0 + g1 + g2;
		printf("  [1-4] 세부 문턱 : 꺼짐 %.1f %%, 섞임 %.1f %%, 켜짐 %.1f %% (격자점 %.0f 개)\n", 100 * g0 / gt, 100 * g1 / gt, 100 * g2 / gt, gt);   // [로그]
		CudaCheck(cudaFree(d_pointN), "d_pointN 해제");
		CudaCheck(cudaFree(d_Aprev), "d_Aprev 해제");
		d_pointN = 0; d_Aprev = 0;
	}

	// (v2) 교차점 목록은 전처리에서만 씀 -> 해제 (렌더 상주 메모리에는 없음)
	double lineMB = ((double)(N_LINES + 1) * sizeof(int) + (double)N_CROSS * sizeof(short)) / (1024 * 1024);
	printf("  교차점 목록 : 직선 %d 개, 교차점 %d 개, %.1f MB (전처리 중에만)\n", N_LINES, N_CROSS, lineMB);   // [로그]
	CudaCheck(cudaFree(d_lineStart), "d_lineStart 해제");
	CudaCheck(cudaFree(d_linePos), "d_linePos 해제");
	d_lineStart = 0; d_linePos = 0;

	// 띠 번호 표와 띠 배열을 GPU 로
	CudaCheck(cudaMalloc(&d_idx, nVox * sizeof(int)), "d_idx 할당");
	CudaCheck(cudaMemcpy(d_idx, idx, nVox * sizeof(int), cudaMemcpyHostToDevice), "d_idx 복사");
	CudaCheck(cudaMalloc(&d_P, (size_t)M_BAND * 6 * sizeof(float)), "d_P 할당");
	CudaCheck(cudaMemcpy(d_P, band.data(), (size_t)M_BAND * 6 * sizeof(float), cudaMemcpyHostToDevice), "d_P 복사");
	free(idx);

	// [로그] 공분산 관련 GPU 메모리 (MB = 1024*1024 바이트)
	double denseMB = (double)nVox * 6 * sizeof(float) / (1024 * 1024);   // 기존 A 또는 B 하나 (밀집)
	double sliceMB = (double)sliceBytes / (1024 * 1024);
	double idxMB = (double)nVox * sizeof(int) / (1024 * 1024);
	double bandMB = (double)M_BAND * 6 * sizeof(float) / (1024 * 1024);
	double nowMB = 2 * sliceMB + idxMB + bandMB;
	printf("  띠 : %d / %zu 격자점 (%.2f %%)\n", M_BAND, nVox, 100.0 * M_BAND / nVox);
	printf("  공분산 GPU 메모리 : 기존 A + B = %.1f MB -> 장 버퍼 A, B 각 %.1f MB + 띠 번호 %.1f MB + 띠 배열 %.1f MB = %.1f MB (%.1f %%)\n",
		2 * denseMB, sliceMB, idxMB, bandMB, nowMB, 100.0 * nowMB / (2 * denseMB));
	printf("  (v2) 전처리 중 최대 = 위 %.1f MB + 교차점 목록 %.1f MB = %.1f MB\n", nowMB, lineMB, nowMB + lineMB);   // [로그]
}


// (2차_4차) 초기화 : 데이터 f 의 크기 설정 -> CPU 할당 -> 읽기·캐스팅·이진화 -> 블록 -> GPU 할당·복사
void MyInit(int f) {
	CUR = f;
	VOLX = FILE_X[f]; VOLY = FILE_Y[f]; VOLZ = FILE_Z[f];
	ISO = FILE_ISO_HU[f] + FILE_HU_OFS[f];   // 파일값 단위 문턱
	BZ_COUNT = VOLZ / BSIZE + (VOLZ % BSIZE != 0);
	BY_COUNT = VOLY / BSIZE + (VOLY % BSIZE != 0);
	BX_COUNT = VOLX / BSIZE + (VOLX % BSIZE != 0);
	size_t nVox = (size_t)VOLX * VOLY * VOLZ;
	size_t nBlk = (size_t)BZ_COUNT * BY_COUNT * BX_COUNT;
	const char* TYPE_NAME[3] = { "unsigned char", "unsigned short", "signed short" };
	printf("\n========== 데이터 %d : %s (%d x %d x %d, %s, ISO_HU = %d, HU_OFS = %d -> 파일값 ISO = %d) ==========\n",   // [로그]
		f + 1, FILE_NAME[f], VOLX, VOLY, VOLZ, TYPE_NAME[FILE_TYPE[f]], FILE_ISO_HU[f], FILE_HU_OFS[f], ISO);
	printf("  블록 %d x %d x %d\n", BX_COUNT, BY_COUNT, BZ_COUNT);                             // [로그]

	//CPU 메모리 : 이진 볼륨(0/1)과 블록만. 원본은 FileRead 에서 한 장씩만 잡았다 버림
	vol = (unsigned char*)malloc(nVox);
	bM = (unsigned char*)malloc(nBlk);
	if (EVAL_REF) refHost = (float*)malloc(nVox * sizeof(float));   // (국제v2 0-1)
	FileRead(f);   // 읽기 + 캐스팅 + 이진화
	printf("binarized (ISO = %d, inside : d >= ISO)\n", ISO);

	GenBlocks(); // 블록별 최대값

	//GPU 메모리 준비
	size_t sliceBytes = (size_t)VOLX * VOLY * 6 * sizeof(float);   // (v1) 장 버퍼 하나
	GpuSetDim(VOLX, VOLY, VOLZ, BY_COUNT, BX_COUNT);
	CudaCheck(cudaGetLastError(), "크기 설정");
	CudaCheck(cudaMalloc(&d_vol, nVox), "d_vol 할당");
	CudaCheck(cudaMemcpy(d_vol, vol, nVox, cudaMemcpyHostToDevice), "d_vol 복사");
	CudaCheck(cudaMalloc(&d_bM, nBlk), "d_bM 할당");
	CudaCheck(cudaMemcpy(d_bM, bM, nBlk, cudaMemcpyHostToDevice), "d_bM 복사");
	CudaCheck(cudaMalloc(&d_Aslice, sliceBytes), "d_Aslice 할당");
	CudaCheck(cudaMalloc(&d_Bslice, sliceBytes), "d_Bslice 할당");
	Bslice = (float*)malloc(sliceBytes);
	CudaCheck(cudaMalloc(&d_img, WIDTH * HEIGHT * 3), "d_img 할당");
	CudaCheck(cudaMalloc(&d_stat, (2 * ITER_CAP + 4) * sizeof(float)), "d_stat 할당");   // (국제v1, 국제v2 : 문턱 칸 +4)
	CudaCheck(cudaMalloc(&d_fbCount, sizeof(int)), "d_fbCount 할당");                     // (국제v2 0-2)
	CudaCheck(cudaMalloc(&d_ang, (size_t)WIDTH * HEIGHT * sizeof(float)), "d_ang 할당");  // (국제v2 0-1)
	std::cout << "GPU 메모리 : 장 버퍼 A, B 각 " << sliceBytes / (1024 * 1024) << " MB" << std::endl;
}

// (2차_4차) 해제 : MyInit 에서 잡은 것 전부
void MyFree() {
	CudaCheck(cudaFree(d_vol), "d_vol 해제");
	CudaCheck(cudaFree(d_bM), "d_bM 해제");
	CudaCheck(cudaFree(d_Aslice), "d_Aslice 해제");   // (v1)
	CudaCheck(cudaFree(d_Bslice), "d_Bslice 해제");   // (v1)
	CudaCheck(cudaFree(d_img), "d_img 해제");
	FreeBand();                                       // (v1, 국제v2 : 설정마다 해제하므로 남은 것만)
	CudaCheck(cudaFree(d_stat), "d_stat 해제");       // (국제v1)
	CudaCheck(cudaFree(d_fbCount), "d_fbCount 해제"); // (국제v2)
	CudaCheck(cudaFree(d_ang), "d_ang 해제");         // (국제v2)
	d_vol = 0; d_bM = 0; d_Aslice = 0; d_Bslice = 0; d_img = 0; d_idx = 0; d_P = 0; d_stat = 0; d_fbCount = 0; d_ang = 0;
	free(vol); free(bM); free(Bslice);
	if (refHost) free(refHost);
	vol = 0; bM = 0; Bslice = 0; refHost = 0;
	std::cout << "해제 완료" << std::endl;   // [로그]
}

// 마지막 데이터의 마지막 사진(가우시안 가장 큰 R)을 창에 띄우기만 함 (렌더·저장은 main 반복에서)
void MyDisplay() {
	glClear(GL_COLOR_BUFFER_BIT);
	glBegin(GL_QUADS);
	float fSize = 1.0f;
	glTexCoord2f(0.0, 0.0); glVertex3f(-fSize, -fSize, 0.0);
	glTexCoord2f(0.0, 1.0); glVertex3f(-fSize, fSize, 0.0);
	glTexCoord2f(1.0, 1.0); glVertex3f(fSize, fSize, 0.0);
	glTexCoord2f(1.0, 0.0); glVertex3f(fSize, -fSize, 0.0);
	glEnd();
	glutSwapBuffers();
}

int main(int argc, char** argv) {
	glutInit(&argc, argv); //GLUT 윈도우 함수
	glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
	glutInitWindowSize(WINDOW_WIDTH, WINDOW_HEIGHT);
	glutCreateWindow("OpenGL Drawing Example");
	glClearColor(0.0, 0.0, 0.0, 0.0);
	glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexEnvf(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_DECAL);
	glEnable(GL_TEXTURE_2D);
	printf("파라미터 : R = %d, sigma = %.2f, sn = %.2f, st = %.2f, sr = %.2f, rho %.2f ~ %.2f, 반복 최대 %d 회, 멈춤 각 %.3f 도\n",   // [로그]
		R_KER, SIGMA, SIGMA_N, SIGMA_T, SIGMA_R, RHO_LO, RHO_HI, ITER_MAX, EPS_DEG);
	if (ITER_MAX > ITER_CAP) { printf("ITER_MAX 가 ITER_CAP 보다 큼\n"); return 1; }

	for (int f = 0; f < RUN_FILES; f++) {   // (국제v3) FILE_COUNT -> RUN_FILES
		MyInit(f);

		char outName[256];
		size_t nVox = (size_t)VOLX * VOLY * VOLZ;
		CudaCheck(cudaMalloc(&d_g1, nVox * sizeof(float)), "d_g1 할당");
		CudaCheck(cudaMalloc(&d_g2, nVox * sizeof(float)), "d_g2 할당");
		if (EVAL_REF) {   // (국제v2 0-1) 기준 볼륨은 데이터마다 한 번
			CudaCheck(cudaMalloc(&d_ref, nVox * sizeof(float)), "d_ref 할당");
			PrepRef();
			EvalCD(f);
		}

		//==================== 제안 : 설정마다 전처리 -> 렌더 -> (0-2) 폴백 표시 -> (0-1) 평가 ====================
		for (int r = 0; r < RUN_COUNT; r++) {
			int pr = RUN_PRESETS[r];
			Preprocess(pr);
			RenderCov();
			snprintf(outName, sizeof(outName), "%d_%s_cov_%s.bmp", f + 1, OUT_NAME, PRESET[pr].name);
			SaveBMP(outName);
			if (MARK_FALLBACK) {
				RenderCovFallback();
				snprintf(outName, sizeof(outName), "%d_%s_cov_%s_fallback.bmp", f + 1, OUT_NAME, PRESET[pr].name);
				SaveBMP(outName);
			}
			if (EVAL_REF) EvalCov(f, PRESET[pr].name);
			FreeBand();
		}

		//==================== 비교 : 가우시안 R 마다 ====================
		for (int g = 0; g < GAUSS_COUNT; g++) {
			const float* d_g = PrepGauss(GAUSS_R[g]);
			RenderG(d_g);
			snprintf(outName, sizeof(outName), "%d_%s_gauss_R%d.bmp", f + 1, OUT_NAME, GAUSS_R[g]);
			SaveBMP(outName);
			if (EVAL_REF) EvalG(f, d_g, GAUSS_R[g]);
		}

		//==================== (1-5) 비교 : Whitaker 제약 평활 (누적 반복) ====================
		if (RUN_WHIT) {   // (국제v3)
			auto t0 = std::chrono::high_resolution_clock::now();
			GpuInitPhi(d_vol, d_g1, nVox);
			int doneIt = 0;
			float* a = d_g1; float* b = d_g2;
			for (int w = 0; w < WHIT_COUNT; w++) {
				while (doneIt < WHIT_ITERS[w]) { GpuWhitStep(a, b, d_vol, WHIT_DT, nVox); float* t = a; a = b; b = t; doneIt++; }
				CudaCheck(cudaGetLastError(), "Whitaker 실행");
				CudaCheck(cudaDeviceSynchronize(), "Whitaker 수행");
				auto t1 = std::chrono::high_resolution_clock::now();
				printf("  Whitaker %d 회 : 누적 %.1f ms\n", doneIt, std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() * 0.001);   // [로그]
				RenderG(a);
				snprintf(outName, sizeof(outName), "%d_%s_whit%d.bmp", f + 1, OUT_NAME, doneIt);
				SaveBMP(outName);
				if (EVAL_REF) EvalWhit(f, a, doneIt);
			}
		}
		CudaCheck(cudaFree(d_g1), "d_g1 해제");
		CudaCheck(cudaFree(d_g2), "d_g2 해제");
		d_g1 = 0; d_g2 = 0;
		if (d_ref) { CudaCheck(cudaFree(d_ref), "d_ref 해제"); d_ref = 0; }

		MyFree();
	}

	glutDisplayFunc(MyDisplay);
	glutMainLoop();   // 창에는 마지막 데이터 사진 
	return 0;
}//