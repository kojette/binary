// cumian_국제_v6_면위게이트 : 국제_v5_1회차폴백 + 최종안 후보 (면 위 기준점, 양쪽 넘침 게이트)
//   기존 커널은 한 글자도 바꾸지 않음. 추가만 : dCentroid1, dGatherFace, dRefineFace, dOverflowBoth, K_Step2Face, GpuStep2Face
//   mode = 0 이면 v5 의 nb (섞기 없음) 와 같은 결과여야 함 (검증 항목)
//   빌드할 때는 .cu 로 바꿀 것
// (아래는 v5 머리 주석)
// cumian_국제_v5_1회차폴백 : 국제_v4_방향상쇄 + 1회차에만 섞기 (gate = 4)
//   바뀐 곳 (v4 대비) : K_Step2Shape 안의 한 줄뿐. 1회차가 끝나면 섞기를 끔 -> 둥근 커널은 출발에만 쓰고 2회차부터 납작한 커널로 다듬음
//   빌드할 때는 .cu 로 바꿀 것
// (아래는 v4 머리 주석)
// cumian_국제_v4_방향상쇄 : 국제_v3_배율비계단 + 판과 모서리를 가르는 새 신호 c (방향 상쇄)
//   바뀐 곳 (v3 대비) : dCancel 추가, K_Step2Shape / GpuStep2Shape 의 useQ -> gate (0 늘 섞기, 1 q, 2 c, 3 섞기 없음) 와 vol 인자. 나머지는 그대로
//   gate = 0, stMax = st 이면 K_Step2 와 같은 결과여야 함 (검증 항목)
//   빌드할 때는 .cu 로 바꿀 것. sigma 3 과 문턱 0.25 ~ 0.35 는 합성 실험에서 정한 임시값
// (아래는 v3 머리 주석)
// cumian_국제_v3_배율비계단 : 국제_v2 (binary new 브랜치 e9e96d4) + 2차 커널의 크기·모양 정하는 식 후보
//   기존 커널·창구 함수는 한 글자도 바꾸지 않음. 아래만 추가
//   [Q 배율비]    dScaleRatio : 둥근 커널을 sigma 2 -> 4 로 키울 때 sqrt(rho) 가 몇 배가 되는가. 판 ~0.5, 모서리 ~1, 휜 면 ~2
//                 혼합(구 쪽으로 섞기)을 판에서만 켬 -> 모서리에서 두 면이 섞이는 것을 막음
//   [D 계단 최소] dStairWidth : 표면 방향 폭 st 를 계단 한 칸 폭 L = 1/tan(alpha) 의 0.45 배 이상으로 (st ~ stMax 안에서)
//   [통째]        dGatherEllip + K_Step2Cov : 법선만 쓰지 않고 공분산의 세 축 길이 비율을 그대로 커널 모양으로 씀
//   빌드할 때는 .cu 로 바꿀 것. 수치 2, 4, 0.01, 0.0025, 0.75, 1.05, 0.45, 8 은 합성 실험에서 정한 임시값
// (아래는 국제_v2 머리 주석)
// cumian_국제_v2_진단평가세부 : GPU 커널 + 창구 함수 (내용은 .cu, 확장자만 .cpp. 빌드할 때는 .cu 로 바꿀 것)
// 바뀐 것 (국제_v1_반복병합 대비) — 기존 커널의 계산은 그대로, 아래만 추가
//   [0-2 폴백 표시] 렌더 법선 계산을 dNormalCov 로 떼어냄. K_RenderCov 에 markFallback 인자 : 1 이면 폴백 화소를 빨강으로, 폴백 화소 수를 셈
//   [0-1 정량 평가] K_EvalCov / K_EvalG / K_EvalCD : 화소마다 (방법 법선) vs (원본 CT 를 약하게 평활한 볼륨의 중앙차분 = 기준 법선) 각도(도). 교점 없음 = -1
//   [1-4 세부 모드] 교차점마다 1차 법선 (K_PointNormal, 사전 패스) + 법선 유사도 가중 모으기 (dGatherAnisoBil)
//                  + K_Step2Detail : 기존 반복 결과 C_기존 과 양방향 결과 C_양방향 을 선 붕괴 폴백 -> 어긋남 문턱으로 섞음
//                  (합성 시뮬레이터 synth_v6 의 MODE=bil FB=1 GATE=1 과 같은 계산. CPU 에뮬레이션으로 격자점별 비트 일치 확인)
//   [1-5 Whitaker] K_InitPhi (phi0 = 2b-1) + K_WhitStep (평균 곡률 흐름 한 반복 + 이진 부호 제약). synth_v6 의 WhitStep 과 같은 식
// (아래는 국제_v1 머리 주석)
// cumian_국제_v1_반복병합 : GPU 커널 + 창구 함수 (내용은 .cu, 미리보기용으로 확장자만 .cpp. 빌드할 때는 .cu 로 바꿀 것)
// 출처
//   국내 : binary 레포 base 브랜치 9cf93e5 의 cumian.cu (exp4 : 교차점 목록 + 장 단위 + 혼합 + 렌더 4종)
//   국제 : binary 레포 new 브랜치 94e5098 의 K_Step2 반복 PCA
// 바뀐 것 (exp4 대비) : K_Step2 와 GpuStep2 만. 나머지 커널은 한 글자도 다르지 않음
//   - K_Step2 본문의 "타원체 모으기" 를 dGatherAniso, "혼합 폭" 을 dBlendWidth 로 떼어냄 (계산은 같음)
//   - K_Step2 에 반복 추가 : 매 회차 기준 공분산에서 n0·rho·혼합을 다시 정함, 변화각 < epsDeg 이면 멈춤
//   - iterMax = 1 이면 exp4(국내 논문) 와 같은 결과여야 함 (검증 항목)
// (아래는 exp4 머리 주석)
// exp4_cumian : 4장 실험용 GPU 커널 (전처리 커널은 v2 와 같음, 렌더는 방법마다 커널 하나)
// 기준 : v2_교차점재사용 cumian. K_LineCount / K_LineFill / K_Step1 / K_Step2 는 v2 와 한 글자도 다르지 않음
// v2 의 K_Render 는 dFindHit + 법선 + dShade 로 나눠 K_RenderCov 가 됨 (계산은 같음)
#include <cuda_runtime.h>
#include <math.h>

// main.cpp 와 반드시 같은 값 (main.cpp 를 바꾸면 여기도 바꿀 것)
#define WIDTH   1024
#define HEIGHT  1024
const int BSIZE = 8;
const int BSHIFT = 3;
// (2차_4차) 볼륨 크기는 데이터마다 다르므로 GPU 상수 메모리에 둔다 (GpuSetDim 이 채움). 커널 본문은 이 이름을 그대로 씀
static __constant__ int VOLX, VOLY, VOLZ, BY_COUNT, BX_COUNT;
static int hVOLX, hVOLY;   // 같은 값의 CPU 쪽 사본 (창구 함수의 스레드 수 계산용)

// 격자점 (x, y, z) 의 이진값 0 또는 1
__device__ int dVoxel(const unsigned char* vol, int x, int y, int z) {
	return vol[(z * VOLY + y) * VOLX + x];
}

// GetDensity 와 같은 삼선형 보간
__device__ float dDensity(const unsigned char* vol, float px, float py, float pz) {
	int ix = (int)px, iy = (int)py, iz = (int)pz;
	float wx = px - ix, wy = py - iy, wz = pz - iz;
	int i000 = (iz * VOLY + iy) * VOLX + ix;
	int DX = 1, DY = VOLX, DZ = VOLX * VOLY;
	float den = vol[i000] * (1 - wx) * (1 - wy) * (1 - wz)
		+ vol[i000 + DX] * (wx) * (1 - wy) * (1 - wz)
		+ vol[i000 + DY] * (1 - wx) * (wy) * (1 - wz)
		+ vol[i000 + DX + DY] * (wx) * (wy) * (1 - wz)
		+ vol[i000 + DZ] * (1 - wx) * (1 - wy) * (wz)
		+vol[i000 + DZ + DX] * (wx) * (1 - wy) * (wz)
		+vol[i000 + DZ + DY] * (1 - wx) * (wy) * (wz)
		+vol[i000 + DZ + DX + DY] * (wx) * (wy) * (wz);
	return den;
}

// isOutside 와 같음
__device__ bool dIsOutside(float px, float py, float pz) {
	if (px >= VOLX - 1) return true;
	if (px < 0) return true;
	if (py >= VOLY - 1) return true;
	if (py < 0) return true;
	if (pz >= VOLZ - 1) return true;
	if (pz < 0) return true;
	return false;
}

// Phi 와 같음 : 안쪽 양수, 바깥 음수 (0.5 = ISO_LEVEL)
__device__ float dPhi(const unsigned char* vol, float px, float py, float pz) {
	if (dIsOutside(px, py, pz)) return 0.0f - 0.5f;
	return dDensity(vol, px, py, pz) - 0.5f;
}

// Jacobi 고유분해 : 끝나면 A 대각 = 고윳값, E 의 열 = 고유벡터
__device__ void dJacobi(float A[3][3], float E[3][3]) {
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++)
			E[i][j] = (i == j) ? 1.0f : 0.0f;
	for (int sweep = 0; sweep < 50; sweep++) {
		float off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
		if (off < 1e-12f) break;
		for (int p = 0; p < 2; p++)
			for (int q = p + 1; q < 3; q++) {
				if (fabsf(A[p][q]) < 1e-20f) continue;
				float th = (A[q][q] - A[p][p]) / (2.0f * A[p][q]);
				float tt = ((th >= 0) ? 1.0f : -1.0f) / (fabsf(th) + sqrtf(th * th + 1.0f));
				float cs = 1.0f / sqrtf(tt * tt + 1.0f), sn = tt * cs;
				for (int k = 0; k < 3; k++) {
					float akp = A[k][p], akq = A[k][q];
					A[k][p] = cs * akp - sn * akq;  A[k][q] = sn * akp + cs * akq;
				}
				for (int k = 0; k < 3; k++) {
					float apk = A[p][k], aqk = A[q][k];
					A[p][k] = cs * apk - sn * aqk;  A[q][k] = sn * apk + cs * aqk;
				}
				for (int k = 0; k < 3; k++) {
					float ekp = E[k][p], ekq = E[k][q];
					E[k][p] = cs * ekp - sn * ekq;  E[k][q] = sn * ekp + cs * ekq;
				}
			}
	}
}

// 공분산 6성분 c 의 고유분해 : lam[0] >= lam[1] >= lam[2], o[k] = lam[k] 의 고유벡터가 있는 E 의 열 번호
__device__ void dEigSorted(const float* c, float lam[3], float E[3][3], int o[3]) {
	float M[3][3];
	M[0][0] = c[0]; M[1][1] = c[1]; M[2][2] = c[2];
	M[0][1] = M[1][0] = c[3];
	M[0][2] = M[2][0] = c[4];
	M[1][2] = M[2][1] = c[5];
	dJacobi(M, E);
	float l[3] = { M[0][0], M[1][1], M[2][2] };
	o[0] = 0; o[1] = 1; o[2] = 2;
	int tmp;
	if (l[o[0]] < l[o[1]]) { tmp = o[0]; o[0] = o[1]; o[1] = tmp; }
	if (l[o[1]] < l[o[2]]) { tmp = o[1]; o[1] = o[2]; o[2] = tmp; }
	if (l[o[0]] < l[o[1]]) { tmp = o[0]; o[0] = o[1]; o[1] = tmp; }
	lam[0] = l[o[0]]; lam[1] = l[o[1]]; lam[2] = l[o[2]];
}


// ==================== (v2) 교차점 재사용 : 직선별 교차점 목록 ====================
// 격자의 "직선" = 한 축 방향으로 쭉 뻗은 격자점 한 줄.  축 a 의 직선은 나머지 두 좌표 (pb, pc) 로 정해짐
// 직선 위 간선 [i, i+1] 이 0<->1 이면 교차점 -> 그 직선의 목록에 i 를 오름차순으로 적어 둠
//
//   직선 번호  = 축 시작번호[a] + pc * DIM[b] + pb      (b = (a+1)%3, c = (a+2)%3 : 1·2단계 루프와 같은 순서)
//   lineStart[직선 번호] ~ lineStart[직선 번호 + 1] - 1  = 그 직선의 교차점이 linePos 에서 차지하는 자리
//   linePos[k]          = 교차점 간선의 시작 위치 i (축 a 좌표)
//
//   예) z축 직선 (x=5, y=7) :  0 0 1 1 1 0 0  ->  간선 1(0->1), 4(1->0) 이 교차 -> 목록 [1, 4]
//
// 1·2단계는 기존과 같은 순서 (축 a -> pb -> pc -> i 오름차순) 로 돌되,
// "i 를 전부 훑으며 v0 + v1 == 1 검사" 대신 "목록에 있는 i 만" 본다
// -> 기존에 아무것도 더하지 않던 간선만 건너뛰므로 더하는 순서와 값이 기존과 같음

// 축 a 의 직선들이 직선 번호에서 시작하는 자리 (축 0 직선 -> 축 1 직선 -> 축 2 직선 순서로 이어 붙임)
__device__ int dLineBase(int a) {
	if (a == 0) return 0;
	if (a == 1) return VOLY * VOLZ;                 // 축 0 직선 개수 = DIM[1] * DIM[2]
	return VOLY * VOLZ + VOLZ * VOLX;               // + 축 1 직선 개수 = DIM[2] * DIM[0]
}

// 직선 번호 id -> 축 a 와 (pb, pc)
__device__ void dLineDecode(int id, int* a, int* pb, int* pc) {
	int DIM[3] = { VOLX, VOLY, VOLZ };
	int n0 = VOLY * VOLZ, n1 = VOLZ * VOLX;
	int aa, local;
	if (id < n0) { aa = 0; local = id; }
	else if (id < n0 + n1) { aa = 1; local = id - n0; }
	else { aa = 2; local = id - n0 - n1; }
	int b = (aa + 1) % 3;
	*a = aa;
	*pb = local % DIM[b];
	*pc = local / DIM[b];
}

// 목록 만들기 1 : 직선마다 교차점 개수 세기 (스레드 하나 = 직선 하나)
__global__ void K_LineCount(const unsigned char* vol, int* lineCount, int nLines) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= nLines) return;
	int a, pb, pc;
	dLineDecode(id, &a, &pb, &pc);
	int DIM[3] = { VOLX, VOLY, VOLZ };
	int b = (a + 1) % 3, c = (a + 2) % 3;
	int n = 0;
	for (int i = 0; i + 1 <= DIM[a] - 1; i++) {
		int q0[3], q1[3];
		q0[a] = i;     q0[b] = pb; q0[c] = pc;
		q1[a] = i + 1; q1[b] = pb; q1[c] = pc;
		int v0 = dVoxel(vol, q0[0], q0[1], q0[2]);
		int v1 = dVoxel(vol, q1[0], q1[1], q1[2]);
		if (v0 + v1 == 1) n++;
	}
	lineCount[id] = n;
}

// 목록 만들기 2 : 직선마다 교차점 위치 i 를 자기 자리에 오름차순으로 적기 (스레드 하나 = 직선 하나)
__global__ void K_LineFill(const unsigned char* vol, const int* lineStart, short* linePos, int nLines) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= nLines) return;
	int a, pb, pc;
	dLineDecode(id, &a, &pb, &pc);
	int DIM[3] = { VOLX, VOLY, VOLZ };
	int b = (a + 1) % 3, c = (a + 2) % 3;
	int k = lineStart[id];
	for (int i = 0; i + 1 <= DIM[a] - 1; i++) {
		int q0[3], q1[3];
		q0[a] = i;     q0[b] = pb; q0[c] = pc;
		q1[a] = i + 1; q1[b] = pb; q1[c] = pc;
		int v0 = dVoxel(vol, q0[0], q0[1], q0[2]);
		int v1 = dVoxel(vol, q1[0], q1[1], q1[2]);
		if (v0 + v1 == 1) { linePos[k] = (short)i; k++; }
	}
}

// 1단계 : 격자점마다 정육면체 창 안 간선 중점으로 가우시안 가중 PCA -> 1차 공분산 (z 한 장, 스레드 하나 = 격자점 하나)
// (v1) covA = z 한 장짜리 버퍼. 칸 번호만 장 안 번호 (y * VOLX + x), z 는 그대로 볼륨 좌표
// (v2) 간선을 전부 훑는 대신 직선 목록에서 창 안의 교차점만 읽음
__global__ void K_Step1(const int* lineStart, const short* linePos, float* covA, int z, int R, float sigma) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= VOLX * VOLY) return;
	int x = id % VOLX, y = id / VOLX;
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float inv2s2 = 1.0f / (2.0f * sigma * sigma);

	float W = 0, M[3] = { 0, 0, 0 };
	float Sxx = 0, Syy = 0, Szz = 0, Sxy = 0, Sxz = 0, Syz = 0;

	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		for (int pb = xq[b] - R; pb <= xq[b] + R; pb++)
			for (int pc = xq[c] - R; pc <= xq[c] + R; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;

				// (v2) 이 직선의 교차점 중 창 범위 [xq[a] - R, xq[a] + R) 안의 것만 (기존 i 루프와 같은 범위·순서)
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < xq[a] - R) continue;
					if (i >= xq[a] + R) break;          // 오름차순이므로 여기서 끝
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;

					float r[3];
					r[0] = (float)(q0[0] - x); r[1] = (float)(q0[1] - y); r[2] = (float)(q0[2] - z);
					r[a] += 0.5f;

					float wj = expf(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * inv2s2);
					W += wj;
					M[0] += wj * r[0]; M[1] += wj * r[1]; M[2] += wj * r[2];
					Sxx += wj * r[0] * r[0]; Syy += wj * r[1] * r[1]; Szz += wj * r[2] * r[2];
					Sxy += wj * r[0] * r[1]; Sxz += wj * r[0] * r[2]; Syz += wj * r[1] * r[2];
				}
			}
	}
	if (W < 1e-6f) return;

	float iW = 1.0f / W;
	float px = M[0] * iW, py = M[1] * iW, pz = M[2] * iW;
	float* A = covA + (y * VOLX + x) * 6;   // (v1) 장 안 칸 번호
	A[0] = Sxx * iW - px * px;
	A[1] = Syy * iW - py * py;
	A[2] = Szz * iW - pz * pz;
	A[3] = Sxy * iW - px * py;
	A[4] = Sxz * iW - px * pz;
	A[5] = Syz * iW - py * pz;
}

// (국제v1) 2단계에서 쓰는 한 번의 타원체 모으기 : n0 로 눕힌 폭 (snU, stU) 의 3시그마 타원체 안 교차점으로 가중 공분산 C
//  base 의 K_Step2 본문(상자 계산 ~ 공분산 6성분)을 함수로 떼어낸 것. 계산 순서·값은 base 와 같음
//  반환값 = W (가중치 합). W < 1e-6 이면 C 는 쓰지 않음
__device__ float dGatherAniso(const int* lineStart, const short* linePos, int x, int y, int z,
	const float n0[3], float snU, float stU, float C[6]) {
	float invSn2 = 1.0f / (snU * snU);
	float invSt2 = 1.0f / (stU * stU);

	// 3시그마 타원체를 덮는 축정렬 상자 반폭 e_k = 3 * sqrt(Σ_kk)
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float e[3];
	for (int k = 0; k < 3; k++)
		e[k] = 3.0f * sqrtf(stU * stU + (snU * snU - stU * stU) * n0[k] * n0[k]);

	float W = 0, M[3] = { 0, 0, 0 };                            // W = Σw, M = Σw r
	float Sxx = 0, Syy = 0, Szz = 0, Sxy = 0, Sxz = 0, Syz = 0;  // Σw r rᵀ 6성분

	// 축 a 방향 직선을 상자 안에서 전부 훑음
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		int Kb = (int)floorf(e[b]);
		int Kc = (int)floorf(e[c]);
		int i0 = (int)floorf(xq[a] - e[a]);
		int i1 = (int)floorf(xq[a] + e[a]);
		for (int pb = xq[b] - Kb; pb <= xq[b] + Kb; pb++)
			for (int pc = xq[c] - Kc; pc <= xq[c] + Kc; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;

				// (v2) 이 직선의 교차점 중 상자 범위 [i0, i1] 안의 것만 (기존 i 루프와 같은 범위·순서)
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < i0) continue;
					if (i > i1) break;                   // 오름차순이므로 여기서 끝
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;

					// 교점 = 간선 중점, 격자점 기준 상대좌표
					float r[3];
					r[0] = (float)(q0[0] - x); r[1] = (float)(q0[1] - y); r[2] = (float)(q0[2] - z);
					r[a] += 0.5f;

					// 마할라노비스 거리 q = (r·n0)²/snU² + (|r|² − (r·n0)²)/stU²
					float rn = r[0] * n0[0] + r[1] * n0[1] + r[2] * n0[2];
					float r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
					float qm = rn * rn * invSn2 + (r2 - rn * rn) * invSt2;
					if (qm > 9.0f) continue;             // 3시그마 타원체 밖

					float wj = expf(-0.5f * qm);
					W += wj;
					M[0] += wj * r[0]; M[1] += wj * r[1]; M[2] += wj * r[2];
					Sxx += wj * r[0] * r[0]; Syy += wj * r[1] * r[1]; Szz += wj * r[2] * r[2];
					Sxy += wj * r[0] * r[1]; Sxz += wj * r[0] * r[2]; Syz += wj * r[1] * r[2];
				}
			}
	}
	if (W < 1e-6f) return W;

	// 가중 공분산 C = Σw r rᵀ / W − p̄ p̄ᵀ
	float iW = 1.0f / W;
	float px = M[0] * iW, py = M[1] * iW, pz = M[2] * iW;
	C[0] = Sxx * iW - px * px;
	C[1] = Syy * iW - py * py;
	C[2] = Szz * iW - pz * pz;
	C[3] = Sxy * iW - px * py;
	C[4] = Sxz * iW - px * pz;
	C[5] = Syz * iW - py * pz;
	return W;
}

// (base) 혼합 : rho = λ3/λ2 -> 섞는 비율 s = smoothstep(rhoLo, rhoHi, rho) -> 두 폭을 각각 직선으로 섞음
//  s = 0 -> (sn, st) 눕힌 타원체,  s = 1 -> (sr, sr) 구
__device__ void dBlendWidth(float rho, float sn, float st, float sr, float rhoLo, float rhoHi, float* snU, float* stU) {
	float t = (rho - rhoLo) / (rhoHi - rhoLo);
	if (t < 0.0f) t = 0.0f;
	if (t > 1.0f) t = 1.0f;
	float s = t * t * (3.0f - 2.0f * t);
	*snU = sn + (sr - sn) * s;   // 법선 방향 폭
	*stU = st + (sr - st) * s;   // 표면 방향 폭
}

// 2단계 : 기준 공분산의 법선 n0 로 눕힌 타원체로 공분산을 다시 구하기를 반복 -> 2차 공분산 (z 한 장)
// (base)    1차 법선을 못 믿는 곳(rho 가 큰 곳)은 타원체를 구 쪽으로 섞는다
// (국제v1)  반복 : 회차 0 의 기준 = 1차 공분산 A,  회차 k 의 기준 = 직전 회차 결과
//           매 회차 기준 공분산에서 n0 와 rho 를 다시 구하고 혼합 비율도 다시 정함 [사용자 결정 : 매 회차 다시]
//           주의 : rhoLo/rhoHi 는 1차(등방, sigma1 = 1) 의 rho 로 정한 구간. 회차 1 부터의 rho 는 눕힌 타원체 공분산의 값이라 분포가 다름
//           멈춤 : 회차 결과 법선과 n0 의 각 < epsDeg 이면 그 격자점은 멈춤, 아니면 iterMax 회까지
//           stat[2*it] += 변화각(도), stat[2*it+1] += 1 : 회차별 평균 변화각 로그용 (main 이 출력)
// (v1) covA, covB = z 한 장짜리 버퍼. 2단계가 1차에서 읽는 곳은 자기 격자점 하나뿐이라 한 장이면 충분
// (v2) 간선을 전부 훑는 대신 직선 목록에서 상자 안의 교차점만 읽음
__global__ void K_Step2(const int* lineStart, const short* linePos, const float* covA, float* covB, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg, float* stat) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= VOLX * VOLY) return;
	int x = id % VOLX, y = id / VOLX;
	int idx = y * VOLX + x;   // (v1) 장 안 칸 번호
	const float* A = covA + idx * 6;   // 1차 공분산 (읽기)
	float* B = covB + idx * 6;         // 2차 공분산 (쓰기)

	// 1차 공분산이 전부 0 = 띠 밖 -> 2차도 0 으로 둠
	int nonzero = 0;
	for (int k = 0; k < 6; k++)
		if (A[k] != 0.0f) nonzero = 1;
	if (nonzero == 0) return;

	// (국제v1) 기준 공분산 ref : 회차 0 은 1차 공분산
	float ref[6];
	for (int k = 0; k < 6; k++) ref[k] = A[k];

	for (int it = 0; it < iterMax; it++) {
		// 기준 공분산 고유분해 -> 가장 작은 고윳값의 고유벡터 = n0,  rho = λ3/λ2
		float lam[3], E[3][3];
		int o[3];
		dEigSorted(ref, lam, E, o);
		float n0[3] = { E[0][o[2]], E[1][o[2]], E[2][o[2]] };
		float rho = (lam[1] > 0.0f) ? lam[2] / lam[1] : 1.0f;

		float snU, stU;
		dBlendWidth(rho, sn, st, sr, rhoLo, rhoHi, &snU, &stU);

		float C[6];
		float W = dGatherAniso(lineStart, linePos, x, y, z, n0, snU, stU, C);
		// 점이 0개 : 회차 0 이면 아무것도 저장하지 않음 (0 유지 = 렌더가 건너뜀, base 와 같음). 회차 1 부터는 직전 결과 B 를 그대로 둠
		if (W < 1e-6f) return;

		for (int k = 0; k < 6; k++) B[k] = C[k];

		// (국제v1) 이번 회차 법선 n1 과 n0 의 각 (부호 무관 : |n1·n0|)
		float lam1[3], E1[3][3];
		int o1[3];
		dEigSorted(C, lam1, E1, o1);
		float d = fabsf(E1[0][o1[2]] * n0[0] + E1[1][o1[2]] * n0[1] + E1[2][o1[2]] * n0[2]);
		if (d > 1.0f) d = 1.0f;
		float angDeg = acosf(d) * 57.29578f;
		atomicAdd(&stat[2 * it], angDeg);
		atomicAdd(&stat[2 * it + 1], 1.0f);

		if (angDeg < epsDeg) break;        // 수렴 : 이 격자점은 여기서 멈춤
		for (int k = 0; k < 6; k++) ref[k] = C[k];   // 다음 회차 기준 = 이번 결과
	}
}

// ==================== (국제v2 1-4) 세부 모드 ====================
// 교차점의 작은 법선 n_j = 그 교차점이 놓인 간선의 양 끝 격자점 1차 공분산을 더한 것의 최소 고유벡터
//  둘 다 1차 공분산이 0 이면 n_j = (0,0,0) -> 모으기에서 유사도 가중을 곱하지 않음
__device__ void dSumMinVec(const float* A0, const float* A1, float* n) {
	float C[6];
	int nz = 0;
	for (int k = 0; k < 6; k++) { C[k] = A0[k] + A1[k]; if (C[k] != 0.0f) nz = 1; }
	if (nz == 0) { n[0] = 0; n[1] = 0; n[2] = 0; return; }
	float lam[3], E[3][3];
	int o[3];
	dEigSorted(C, lam, E, o);
	n[0] = E[0][o[2]]; n[1] = E[1][o[2]]; n[2] = E[2][o[2]];
}

// 사전 패스 (장 z 한 번) : 양 끝이 장 z-1, z 안에 있는 교차점의 n_j 를 채움
//  스레드 [0, VOLY)           : 축 0 (x) 직선 (y = t, z)        -> 양 끝 모두 장 z
//  스레드 [VOLY, VOLY + VOLX) : 축 1 (y) 직선 (x = t - VOLY, z) -> 양 끝 모두 장 z
//  스레드 [VOLY + VOLX, ... + VOLX*VOLY) : 축 2 (z) 직선 (x, y) 중 간선 (z-1 -> z) -> 양 끝 장 z-1, z  (z >= 1 일 때만)
//  Aprev = 장 z-1 의 1차 공분산, Acur = 장 z 의 1차 공분산 (장 안 칸 번호 y * VOLX + x)
__global__ void K_PointNormal(const int* lineStart, const short* linePos, const float* Aprev, const float* Acur, int z, float* pointN) {
	int t = blockIdx.x * blockDim.x + threadIdx.x;
	int nX = VOLY, nY = VOLX, nZ = VOLX * VOLY;
	if (t < nX) {
		int y = t;
		int line = dLineBase(0) + z * VOLY + y;
		for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
			int i = linePos[k];
			dSumMinVec(Acur + (y * VOLX + i) * 6, Acur + (y * VOLX + i + 1) * 6, pointN + (size_t)k * 3);
		}
	}
	else if (t < nX + nY) {
		int x = t - nX;
		int line = dLineBase(1) + x * VOLZ + z;
		for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
			int i = linePos[k];
			dSumMinVec(Acur + (i * VOLX + x) * 6, Acur + ((i + 1) * VOLX + x) * 6, pointN + (size_t)k * 3);
		}
	}
	else if (t < nX + nY + nZ) {
		if (z < 1) return;
		int id = t - nX - nY;
		int x = id % VOLX, y = id / VOLX;
		int line = dLineBase(2) + y * VOLX + x;
		for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
			int i = linePos[k];
			if (i < z - 1) continue;
			if (i > z - 1) break;               // 오름차순
			dSumMinVec(Aprev + (y * VOLX + x) * 6, Acur + (y * VOLX + x) * 6, pointN + (size_t)k * 3);
		}
	}
}

// dGatherAniso 와 같고, 점마다 w *= exp(-(1 - (n_j·n0)^2) / (2 tau2)) 만 더함 (tau2 = sin^2 τ)
__device__ float dGatherAnisoBil(const int* lineStart, const short* linePos, const float* pointN, float tau2, int x, int y, int z,
	const float n0[3], float snU, float stU, float C[6]) {
	float invSn2 = 1.0f / (snU * snU);
	float invSt2 = 1.0f / (stU * stU);
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float e[3];
	for (int k = 0; k < 3; k++)
		e[k] = 3.0f * sqrtf(stU * stU + (snU * snU - stU * stU) * n0[k] * n0[k]);

	float W = 0, M[3] = { 0, 0, 0 };
	float Sxx = 0, Syy = 0, Szz = 0, Sxy = 0, Sxz = 0, Syz = 0;
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		int Kb = (int)floorf(e[b]);
		int Kc = (int)floorf(e[c]);
		int i0 = (int)floorf(xq[a] - e[a]);
		int i1 = (int)floorf(xq[a] + e[a]);
		for (int pb = xq[b] - Kb; pb <= xq[b] + Kb; pb++)
			for (int pc = xq[c] - Kc; pc <= xq[c] + Kc; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < i0) continue;
					if (i > i1) break;
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;
					float r[3];
					r[0] = (float)(q0[0] - x); r[1] = (float)(q0[1] - y); r[2] = (float)(q0[2] - z);
					r[a] += 0.5f;
					float rn = r[0] * n0[0] + r[1] * n0[1] + r[2] * n0[2];
					float r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
					float qm = rn * rn * invSn2 + (r2 - rn * rn) * invSt2;
					if (qm > 9.0f) continue;
					float wj = expf(-0.5f * qm);
					const float* nj = pointN + (size_t)k * 3;
					if (nj[0] != 0.0f || nj[1] != 0.0f || nj[2] != 0.0f) {   // 유사도 가중 (n_j 가 없으면 곱하지 않음)
						float d = nj[0] * n0[0] + nj[1] * n0[1] + nj[2] * n0[2];
						wj *= expf(-(1.0f - d * d) / (2.0f * tau2));
					}
					W += wj;
					M[0] += wj * r[0]; M[1] += wj * r[1]; M[2] += wj * r[2];
					Sxx += wj * r[0] * r[0]; Syy += wj * r[1] * r[1]; Szz += wj * r[2] * r[2];
					Sxy += wj * r[0] * r[1]; Sxz += wj * r[0] * r[2]; Syz += wj * r[1] * r[2];
				}
			}
	}
	if (W < 1e-6f) return W;
	float iW = 1.0f / W;
	float px = M[0] * iW, py = M[1] * iW, pz = M[2] * iW;
	C[0] = Sxx * iW - px * px;
	C[1] = Syy * iW - py * py;
	C[2] = Szz * iW - pz * pz;
	C[3] = Sxy * iW - px * py;
	C[4] = Sxz * iW - px * pz;
	C[5] = Syz * iW - py * pz;
	return W;
}

__device__ float dSmooth(float lo, float hi, float v) {
	float t = (v - lo) / (hi - lo);
	if (t < 0.0f) t = 0.0f;
	if (t > 1.0f) t = 1.0f;
	return t * t * (3.0f - 2.0f * t);
}

// 2단계 (세부 모드) : 결과 = 어긋남 문턱으로 C_기존(반복 iterMax 회) 과 C_양방향(+선 붕괴 폴백, bilIter 회) 을 섞은 것 (대각합 1 로 맞춰 섞음)
//  1) C_기존  : K_Step2 와 같은 반복 (매 회차 n0·rho·혼합 재계산). stat[2*it], stat[2*it+1] 도 같게 기록
//  2) C_양방향 : 기준 = 1차 공분산 A 에서 시작, dGatherAnisoBil 로 bilIter 회 반복 (매 회차 혼합 재계산)
//  3) 선 붕괴 폴백 : L = λ2/λ1 (C_양방향), sb = smooth(fbLo, fbHi, L), C' = sb C_양방향/tr + (1-sb) C_기존/tr
//  4) 어긋남 문턱 : a = ∠(n(C'), n(C_기존)) (도), sg = smooth(gLo, gHi, a), 결과 = sg C'/tr + (1-sg) C_기존/tr
//  stat[2*ITERCAP + 0/1/2] += 1 : 문턱 꺼짐 / 섞임 / 켜짐 격자점 수
__global__ void K_Step2Detail(const int* lineStart, const short* linePos, const float* pointN, const float* covA, float* covB, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg,
	float tau2, int bilIter, float fbLo, float fbHi, float gLo, float gHi, float* stat, int iterCap) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= VOLX * VOLY) return;
	int x = id % VOLX, y = id / VOLX;
	int idx = y * VOLX + x;
	const float* A = covA + idx * 6;
	float* B = covB + idx * 6;
	int nonzero = 0;
	for (int k = 0; k < 6; k++)
		if (A[k] != 0.0f) nonzero = 1;
	if (nonzero == 0) return;

	// 1) C_기존 (K_Step2 와 같은 계산)
	float cb[6] = { 0, 0, 0, 0, 0, 0 };
	int haveB = 0;
	float ref[6];
	for (int k = 0; k < 6; k++) ref[k] = A[k];
	for (int it = 0; it < iterMax; it++) {
		float lam[3], E[3][3];
		int o[3];
		dEigSorted(ref, lam, E, o);
		float n0[3] = { E[0][o[2]], E[1][o[2]], E[2][o[2]] };
		float rho = (lam[1] > 0.0f) ? lam[2] / lam[1] : 1.0f;
		float snU, stU;
		dBlendWidth(rho, sn, st, sr, rhoLo, rhoHi, &snU, &stU);
		float C[6];
		float W = dGatherAniso(lineStart, linePos, x, y, z, n0, snU, stU, C);
		if (W < 1e-6f) break;
		for (int k = 0; k < 6; k++) cb[k] = C[k];
		haveB = 1;
		float lam1[3], E1[3][3];
		int o1[3];
		dEigSorted(C, lam1, E1, o1);
		float d = fabsf(E1[0][o1[2]] * n0[0] + E1[1][o1[2]] * n0[1] + E1[2][o1[2]] * n0[2]);
		if (d > 1.0f) d = 1.0f;
		float angDeg = acosf(d) * 57.29578f;
		atomicAdd(&stat[2 * it], angDeg);
		atomicAdd(&stat[2 * it + 1], 1.0f);
		if (angDeg < epsDeg) break;
		for (int k = 0; k < 6; k++) ref[k] = C[k];
	}

	// 2) C_양방향
	float cl[6] = { 0, 0, 0, 0, 0, 0 };
	int haveL = 0;
	for (int k = 0; k < 6; k++) ref[k] = A[k];
	for (int it = 0; it < bilIter; it++) {
		float lam[3], E[3][3];
		int o[3];
		dEigSorted(ref, lam, E, o);
		float n0[3] = { E[0][o[2]], E[1][o[2]], E[2][o[2]] };
		float rho = (lam[1] > 0.0f) ? lam[2] / lam[1] : 1.0f;
		float snU, stU;
		dBlendWidth(rho, sn, st, sr, rhoLo, rhoHi, &snU, &stU);
		float C[6];
		float W = dGatherAnisoBil(lineStart, linePos, pointN, tau2, x, y, z, n0, snU, stU, C);
		if (W < 1e-6f) break;
		for (int k = 0; k < 6; k++) { cl[k] = C[k]; ref[k] = C[k]; }
		haveL = 1;
	}

	float trb = haveB ? cb[0] + cb[1] + cb[2] : 0.0f;
	float trl = haveL ? cl[0] + cl[1] + cl[2] : 0.0f;
	if (trb <= 0.0f && trl <= 0.0f) return;              // 둘 다 없음 -> 0 유지
	if (trb <= 0.0f) { for (int k = 0; k < 6; k++) B[k] = cl[k] / trl; return; }
	if (trl <= 0.0f) { for (int k = 0; k < 6; k++) B[k] = cb[k] / trb; atomicAdd(&stat[2 * iterCap + 0], 1.0f); return; }

	// 3) 선 붕괴 폴백
	float lamL[3], EL[3][3];
	int oL[3];
	dEigSorted(cl, lamL, EL, oL);
	float L = (lamL[0] > 0.0f) ? lamL[1] / lamL[0] : 0.0f;
	float sb = dSmooth(fbLo, fbHi, L);
	float cp[6];
	for (int k = 0; k < 6; k++) cp[k] = sb * cl[k] / trl + (1.0f - sb) * cb[k] / trb;

	// 4) 어긋남 문턱
	float lamP[3], EP[3][3], lamB[3], EB[3][3];
	int oP[3], oB[3];
	dEigSorted(cp, lamP, EP, oP);
	dEigSorted(cb, lamB, EB, oB);
	float d = fabsf(EP[0][oP[2]] * EB[0][oB[2]] + EP[1][oP[2]] * EB[1][oB[2]] + EP[2][oP[2]] * EB[2][oB[2]]);
	if (d > 1.0f) d = 1.0f;
	float ang = acosf(d) * 57.29578f;
	float sg = dSmooth(gLo, gHi, ang);
	float trp = cp[0] + cp[1] + cp[2];
	for (int k = 0; k < 6; k++) B[k] = sg * cp[k] / trp + (1.0f - sg) * cb[k] / trb;
	if (sg <= 0.0f) atomicAdd(&stat[2 * iterCap + 0], 1.0f);
	else if (sg >= 1.0f) atomicAdd(&stat[2 * iterCap + 2], 1.0f);
	else atomicAdd(&stat[2 * iterCap + 1], 1.0f);
}

// ==================== (국제v3) 2차 커널의 크기·모양 정하기 ====================
// (Q) 둥근 커널 (폭 s) 하나로 잰 rho = λ3/λ2.  점이 없으면 0
__device__ float dRhoRound(const int* lineStart, const short* linePos, int x, int y, int z, float s) {
	float n[3] = { 0, 0, 1 };          // 두 폭이 같으면 구 -> 방향은 아무거나
	float C[6];
	float W = dGatherAniso(lineStart, linePos, x, y, z, n, s, s, C);
	if (W < 1e-6f) return 0.0f;
	float lam[3], E[3][3];
	int o[3];
	dEigSorted(C, lam, E, o);
	return (lam[1] > 0.0f) ? lam[2] / lam[1] : 1.0f;
}

// (Q) 배율비 q = sqrt(rho4) / sqrt(rho2).  판 ~0.5 (크게 보면 더 납작), 모서리 ~1 (크게 봐도 같음), 휜 면 ~2 (크게 보면 더 휨)
//  계단만으로 생기는 rho = (0.2 / sigma)^2 을 먼저 뺌 : sigma 2 -> 0.01, sigma 4 -> 0.0025
__device__ float dScaleRatio(const int* lineStart, const short* linePos, int x, int y, int z) {
	float r2 = dRhoRound(lineStart, linePos, x, y, z, 2.0f) - 0.01f;
	float r4 = dRhoRound(lineStart, linePos, x, y, z, 4.0f) - 0.0025f;
	if (r2 < 1e-6f) r2 = 1e-6f;
	if (r4 < 0.0f) r4 = 0.0f;
	return sqrtf(r4 / r2);
}

// (c) 방향 상쇄 : 교차점마다 0 -> 1 로 넘어가는 방향 d (축마다 +1 또는 -1) 를 둥근 커널 (폭 s) 로 더함
//  c = (축별 합의 크기를 모두 더한 것) / (전체 무게).  한 면 = 1, 앞면과 뒷면이 같은 무게로 맞서면 0
//  얇은 판 : 앞면 (위), 뒷면 (아래) -> 지워짐 -> 작음.   모서리 : 좌우만 지워지고 위쪽은 남음 -> 큼
__device__ float dCancel(const unsigned char* vol, const int* lineStart, const short* linePos, int x, int y, int z, float s) {
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	int R = (int)(3.0f * s);
	float inv2s2 = 1.0f / (2.0f * s * s);
	float W = 0;                          // 전체 무게
	float sum[3] = { 0, 0, 0 };           // 축별 방향 합
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		for (int pb = xq[b] - R; pb <= xq[b] + R; pb++)
			for (int pc = xq[c] - R; pc <= xq[c] + R; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < xq[a] - R) continue;
					if (i >= xq[a] + R) break;      // 오름차순
					float ra = (float)(i - xq[a]) + 0.5f;
					float rb = (float)(pb - xq[b]);
					float rc = (float)(pc - xq[c]);
					float r2 = ra * ra + rb * rb + rc * rc;
					if (r2 > 9.0f * s * s) continue;
					float wj = expf(-r2 * inv2s2);
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;
					float d = 1.0f - 2.0f * dVoxel(vol, q0[0], q0[1], q0[2]);   // 앞 격자점이 0 이면 +1 (0 -> 1), 1 이면 -1 (1 -> 0)
					W += wj;
					sum[a] += wj * d;
				}
			}
	}
	if (W < 1e-6f) return 1.0f;           // 점이 없으면 판이 아닌 것으로 봄
	return (fabsf(sum[0]) + fabsf(sum[1]) + fabsf(sum[2])) / W;
}

// (D) 계단 한 칸 폭 L = 1 / tan(alpha), alpha = 법선과 가장 가까운 격자축 사이의 각.  폭 = 0.45 L 을 [st, stMax] 로 자름
__device__ float dStairWidth(const float n0[3], float st, float stMax) {
	float m = fmaxf(fabsf(n0[0]), fmaxf(fabsf(n0[1]), fabsf(n0[2])));   // cos(alpha)
	float s2 = 1.0f - m * m;                                             // sin(alpha)^2
	if (s2 < 1e-12f) s2 = 1e-12f;                                        // 축과 나란한 면 -> L 아주 큼 -> stMax
	float w = 0.45f * m / sqrtf(s2);
	if (w < st) w = st;
	if (w > stMax) w = stMax;
	return w;
}

// 2단계 (Q, D) : K_Step2 와 같은 반복. 다른 곳은 (D) 와 (Q) 두 군데뿐
//  gate (v4) : 혼합을 어디서 허락하나.  0 = 어디서나 (기존), 1 = q 로 판이라 본 곳만, 2 = c 로 판이라 본 곳만, 3 = 아무 데서도 안 함, 4 = 1회차에만 (v5)
//  stMax    : (D) 표면 방향 폭의 상한. st 와 같으면 (D) 꺼짐
//  stat[2*iterCap + 0] += 1 : 판별한 격자점,  +1 : 그중 혼합을 절반 넘게 끈 격자점,  +2 : 마지막 회차에 (D) 로 폭이 넓어진 격자점
__global__ void K_Step2Shape(const unsigned char* vol, const int* lineStart, const short* linePos, const float* covA, float* covB, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg, int gate, float stMax, float* stat, int iterCap) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= VOLX * VOLY) return;
	int x = id % VOLX, y = id / VOLX;
	int idx = y * VOLX + x;
	const float* A = covA + idx * 6;   // 1차 공분산 (읽기)
	float* B = covB + idx * 6;         // 2차 공분산 (쓰기)
	int nonzero = 0;
	for (int k = 0; k < 6; k++)
		if (A[k] != 0.0f) nonzero = 1;
	if (nonzero == 0) return;

	float ref[6];
	for (int k = 0; k < 6; k++) ref[k] = A[k];
	float keep = 1.0f;                 // 혼합을 남기는 비율. 1 = 그대로, 0 = 끔
	if (gate == 3) keep = 0.0f;
	int done = 0;                      // 판별은 격자점마다 많아야 한 번
	float stLast = st;

	for (int it = 0; it < iterMax; it++) {
		float lam[3], E[3][3];
		int o[3];
		dEigSorted(ref, lam, E, o);
		float n0[3] = { E[0][o[2]], E[1][o[2]], E[2][o[2]] };
		float rho = (lam[1] > 0.0f) ? lam[2] / lam[1] : 1.0f;

		// 혼합이 켜질 곳 (rho > rhoLo) 에서만 판별 : 나머지는 어차피 섞지 않으므로 결과가 같고 빠름
		if ((gate == 1 || gate == 2) && done == 0 && rho > rhoLo) {
			if (gate == 1) keep = 1.0f - dSmooth(0.75f, 1.05f, dScaleRatio(lineStart, linePos, x, y, z));
			else           keep = 1.0f - dSmooth(0.25f, 0.35f, dCancel(vol, lineStart, linePos, x, y, z, 3.0f));
			done = 1;
			atomicAdd(&stat[2 * iterCap + 0], 1.0f);
			if (keep < 0.5f) atomicAdd(&stat[2 * iterCap + 1], 1.0f);
		}

		// (D) 표면 방향 폭
		float stD = dStairWidth(n0, st, stMax);
		stLast = stD;

		// 혼합 : dBlendWidth 와 같은 식, 비율에 keep 만 곱함
		float s = dSmooth(rhoLo, rhoHi, rho) * keep;
		float snU = sn + (sr - sn) * s;
		float stU = stD + (sr - stD) * s;

		float C[6];
		float W = dGatherAniso(lineStart, linePos, x, y, z, n0, snU, stU, C);
		if (W < 1e-6f) return;
		for (int k = 0; k < 6; k++) B[k] = C[k];

		// 회차별 변화각 (K_Step2 와 같음)
		float lam1[3], E1[3][3];
		int o1[3];
		dEigSorted(C, lam1, E1, o1);
		float d = fabsf(E1[0][o1[2]] * n0[0] + E1[1][o1[2]] * n0[1] + E1[2][o1[2]] * n0[2]);
		if (d > 1.0f) d = 1.0f;
		float angDeg = acosf(d) * 57.29578f;
		atomicAdd(&stat[2 * it], angDeg);
		atomicAdd(&stat[2 * it + 1], 1.0f);
		if (angDeg < epsDeg) break;
		if (gate == 4) keep = 0.0f;        // (국제v5) 1회차가 끝났으므로 2회차부터 섞지 않음
		for (int k = 0; k < 6; k++) ref[k] = C[k];
	}
	if (stLast > st) atomicAdd(&stat[2 * iterCap + 2], 1.0f);
}

// ==================== (국제v6) 면 위 기준점 + 양쪽 넘침 게이트 ====================
// 모든 좌표는 격자점 x 를 원점으로 하는 상대좌표 (단위 : 복셀)

// 1차 (정육면체 창 R, 폭 sigma) 의 무게중심만 다시 구함. K_Step1 과 같은 점, 같은 무게. (1차 버퍼에는 공분산 6개만 있고 무게중심이 없어서)
__device__ void dCentroid1(const int* lineStart, const short* linePos, int x, int y, int z, int R, float sigma, float cen[3]) {
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float inv2s2 = 1.0f / (2.0f * sigma * sigma);
	float W = 0, M[3] = { 0, 0, 0 };
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		for (int pb = xq[b] - R; pb <= xq[b] + R; pb++)
			for (int pc = xq[c] - R; pc <= xq[c] + R; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < xq[a] - R) continue;
					if (i >= xq[a] + R) break;
					float r[3];
					r[a] = (float)(i - xq[a]) + 0.5f;
					r[b] = (float)(pb - xq[b]);
					r[c] = (float)(pc - xq[c]);
					float wj = expf(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * inv2s2);
					W += wj;
					M[0] += wj * r[0]; M[1] += wj * r[1]; M[2] += wj * r[2];
				}
			}
	}
	for (int k = 0; k < 3; k++) cen[k] = (W > 1e-6f) ? M[k] / W : 0.0f;
}

// 납작한 커널 모으기 : dGatherAniso 와 같은 식. 다른 곳은 (1) 무게를 재는 기준점이 격자점이 아니라 off, (2) 무게중심 cen 도 돌려줌
//  off = (0,0,0) 이면 dGatherAniso 와 같은 결과
__device__ float dGatherFace(const int* lineStart, const short* linePos, int x, int y, int z,
	const float off[3], const float n0[3], float sn, float st, float C[6], float cen[3]) {
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float invSn2 = 1.0f / (sn * sn), invSt2 = 1.0f / (st * st);
	float e[3];   // 3시그마 타원체를 덮는 상자 반폭
	for (int k = 0; k < 3; k++)
		e[k] = 3.0f * sqrtf(st * st + (sn * sn - st * st) * n0[k] * n0[k]);

	float W = 0, M[3] = { 0, 0, 0 };
	float Sxx = 0, Syy = 0, Szz = 0, Sxy = 0, Sxz = 0, Syz = 0;
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		int b0 = xq[b] + (int)ceilf(off[b] - e[b]), b1 = xq[b] + (int)floorf(off[b] + e[b]);
		int c0 = xq[c] + (int)ceilf(off[c] - e[c]), c1 = xq[c] + (int)floorf(off[c] + e[c]);
		int i0 = xq[a] + (int)floorf(off[a] - e[a]), i1 = xq[a] + (int)floorf(off[a] + e[a]);
		for (int pb = b0; pb <= b1; pb++)
			for (int pc = c0; pc <= c1; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < i0) continue;
					if (i > i1) break;
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;

					// 교차점 위치 - 기준점
					float r[3];
					r[0] = (float)(q0[0] - x); r[1] = (float)(q0[1] - y); r[2] = (float)(q0[2] - z);
					r[a] += 0.5f;
					r[0] -= off[0]; r[1] -= off[1]; r[2] -= off[2];

					float rn = r[0] * n0[0] + r[1] * n0[1] + r[2] * n0[2];
					float r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
					float qm = rn * rn * invSn2 + (r2 - rn * rn) * invSt2;
					if (qm > 9.0f) continue;

					float wj = expf(-0.5f * qm);
					W += wj;
					M[0] += wj * r[0]; M[1] += wj * r[1]; M[2] += wj * r[2];
					Sxx += wj * r[0] * r[0]; Syy += wj * r[1] * r[1]; Szz += wj * r[2] * r[2];
					Sxy += wj * r[0] * r[1]; Sxz += wj * r[0] * r[2]; Syz += wj * r[1] * r[2];
				}
			}
	}
	if (W < 1e-6f) return W;
	float iW = 1.0f / W;
	float px = M[0] * iW, py = M[1] * iW, pz = M[2] * iW;
	C[0] = Sxx * iW - px * px;
	C[1] = Syy * iW - py * py;
	C[2] = Szz * iW - pz * pz;
	C[3] = Sxy * iW - px * py;
	C[4] = Sxz * iW - px * pz;
	C[5] = Syz * iW - py * pz;
	cen[0] = off[0] + px; cen[1] = off[1] + py; cen[2] = off[2] + pz;   // 다시 격자점 원점으로
	return W;
}

// 납작한 커널을 iterMax 회 반복. 섞기 없음
//  useFace = 1 : 회차마다 기준점을 면 위로  off = n (n · (무게중심 - 격자점)).   0 : 격자점 그대로
//  돌려주는 값 : 마지막 공분산 C, 마지막 법선 n1, 마지막 기준점 off.  반환 0 = 점이 하나도 없었음
__device__ int dRefineFace(const int* lineStart, const short* linePos, int x, int y, int z, const float A[6], const float cen1[3],
	float sn, float st, int iterMax, float epsDeg, int useFace, float C[6], float n1[3], float off[3], float* stat) {
	float ref[6], cen[3];
	for (int k = 0; k < 6; k++) ref[k] = A[k];
	for (int k = 0; k < 3; k++) { cen[k] = cen1[k]; off[k] = 0.0f; }
	int ok = 0;
	for (int it = 0; it < iterMax; it++) {
		float lam[3], E[3][3];
		int o[3];
		dEigSorted(ref, lam, E, o);
		float n0[3] = { E[0][o[2]], E[1][o[2]], E[2][o[2]] };

		if (useFace) {   // 법선 방향으로만 옮김 (표면 방향으로는 격자점 자리 그대로)
			float h = n0[0] * cen[0] + n0[1] * cen[1] + n0[2] * cen[2];
			for (int k = 0; k < 3; k++) off[k] = n0[k] * h;
		}

		float T[6];
		float W = dGatherFace(lineStart, linePos, x, y, z, off, n0, sn, st, T, cen);
		if (W < 1e-6f) return ok;                    // 점이 없으면 직전 회차 결과를 씀
		for (int k = 0; k < 6; k++) C[k] = T[k];
		ok = 1;

		float lam1[3], E1[3][3];
		int o1[3];
		dEigSorted(C, lam1, E1, o1);
		for (int k = 0; k < 3; k++) n1[k] = E1[k][o1[2]];
		float d = fabsf(n1[0] * n0[0] + n1[1] * n0[1] + n1[2] * n0[2]);
		if (d > 1.0f) d = 1.0f;
		float angDeg = acosf(d) * 57.29578f;
		if (stat) { atomicAdd(&stat[2 * it], angDeg); atomicAdd(&stat[2 * it + 1], 1.0f); }
		if (angDeg < epsDeg) break;
		for (int k = 0; k < 6; k++) ref[k] = C[k];
	}
	return ok;
}

// 양쪽 넘침 게이트 : (위로 넘친 점이 있다) AND (아래로 넘친 점이 있다) 이면 1
//  넘침 = 기준점에서 법선 방향으로 3 sn (= 1.8, 납작한 커널의 두께) 보다 멀리 나간 교차점
//  보는 범위 = 표면 방향 2 st, 법선 방향 2 st [Claude 임시값, 합성 실험에서 쓴 값]
//  이 면과 같은 쪽을 보는 점만 셈 : 얇은 판의 뒷면은 반대쪽을 보므로 넘침으로 치지 않음
__device__ int dOverflowBoth(const unsigned char* vol, const int* lineStart, const short* linePos, int x, int y, int z,
	const float off[3], const float n[3], float sn, float st) {
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float R = 2.0f * st, lim = 3.0f * sn;
	float e[3];   // 반지름 R, 반높이 R 인 원기둥을 덮는 상자 반폭
	for (int k = 0; k < 3; k++) {
		float t = 1.0f - n[k] * n[k];
		if (t < 0.0f) t = 0.0f;
		e[k] = R * (fabsf(n[k]) + sqrtf(t));
	}
	float side = 0.0f;                 // 이 면이 보는 쪽 (가까운 점들의 방향 합)
	int up[2] = { 0, 0 }, dn[2] = { 0, 0 };   // [0] = n 과 반대쪽을 보는 점, [1] = n 쪽을 보는 점
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		int b0 = xq[b] + (int)ceilf(off[b] - e[b]), b1 = xq[b] + (int)floorf(off[b] + e[b]);
		int c0 = xq[c] + (int)ceilf(off[c] - e[c]), c1 = xq[c] + (int)floorf(off[c] + e[c]);
		int i0 = xq[a] + (int)floorf(off[a] - e[a]), i1 = xq[a] + (int)floorf(off[a] + e[a]);
		for (int pb = b0; pb <= b1; pb++)
			for (int pc = c0; pc <= c1; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < i0) continue;
					if (i > i1) break;
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;
					float r[3];
					r[0] = (float)(q0[0] - x) - off[0]; r[1] = (float)(q0[1] - y) - off[1]; r[2] = (float)(q0[2] - z) - off[2];
					r[a] += 0.5f;
					float h = r[0] * n[0] + r[1] * n[1] + r[2] * n[2];           // 법선 방향 높이
					float t2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] - h * h;    // 표면 방향 거리의 제곱
					if (t2 > R * R || fabsf(h) > R) continue;

					// 점이 보는 쪽 : 앞 격자점이 1 이면 바깥은 +축, 0 이면 -축. 법선과의 내적 부호로 두 무리로 나눔
					float o = (dVoxel(vol, q0[0], q0[1], q0[2]) == 1 ? 1.0f : -1.0f) * n[a];
					side += o * expf(-0.5f * (t2 / (st * st) + h * h / (sn * sn)));
					if (o == 0.0f) continue;
					int g = (o > 0.0f) ? 1 : 0;
					if (h > lim) up[g] = 1;
					if (h < -lim) dn[g] = 1;
				}
			}
	}
	if (side == 0.0f) return 0;
	int g = (side > 0.0f) ? 1 : 0;
	return (up[g] == 1 && dn[g] == 1) ? 1 : 0;   // AND
}

// 2단계 (국제v6)
//  mode : 0 = 둘 다 끔 (nb 와 같아야 함, 검증 항목),  1 = 면 위 기준점,  2 = 게이트,  3 = 둘 다
//  게이트가 켜진 격자점은 표면 방향 폭을 stSmall 로 줄여 1차 공분산부터 다시 반복
//  stat[2*iterCap + 0] += 1 : 게이트를 잰 격자점,  +1 : 그중 켜진 격자점
__global__ void K_Step2Face(const unsigned char* vol, const int* lineStart, const short* linePos, const float* covA, float* covB, int z,
	int R1, float sigma1, float sn, float st, float stSmall, int iterMax, float epsDeg, int mode, float* stat, int iterCap) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= VOLX * VOLY) return;
	int x = id % VOLX, y = id / VOLX;
	int idx = y * VOLX + x;
	const float* A = covA + idx * 6;   // 1차 공분산 (읽기)
	float* B = covB + idx * 6;         // 2차 공분산 (쓰기)
	int nonzero = 0;
	for (int k = 0; k < 6; k++)
		if (A[k] != 0.0f) nonzero = 1;
	if (nonzero == 0) return;

	int useFace = mode & 1, useGate = (mode >> 1) & 1;
	float cen1[3] = { 0, 0, 0 };
	if (useFace) dCentroid1(lineStart, linePos, x, y, z, R1, sigma1, cen1);

	// 1) 넓은 커널 st 로 반복
	float C[6], n[3], off[3];
	if (dRefineFace(lineStart, linePos, x, y, z, A, cen1, sn, st, iterMax, epsDeg, useFace, C, n, off, stat) == 0) return;

	// 2) 게이트 : 위아래로 다 넘치면 좁은 커널 stSmall 로 처음부터 다시
	if (useGate) {
		atomicAdd(&stat[2 * iterCap + 0], 1.0f);
		if (dOverflowBoth(vol, lineStart, linePos, x, y, z, off, n, sn, st) == 1) {
			atomicAdd(&stat[2 * iterCap + 1], 1.0f);
			float C2[6], n2[3], off2[3];
			if (dRefineFace(lineStart, linePos, x, y, z, A, cen1, sn, stSmall, iterMax, epsDeg, useFace, C2, n2, off2, 0) == 1)
				for (int k = 0; k < 6; k++) C[k] = C2[k];
		}
	}
	for (int k = 0; k < 6; k++) B[k] = C[k];
}

// (통째) 세 축 e1, e2, e3 과 폭 s1, s2, s3 을 모두 따로 쓰는 타원체 모으기. V 의 행 = 축. 나머지는 dGatherAniso 와 같음
__device__ float dGatherEllip(const int* lineStart, const short* linePos, int x, int y, int z,
	float V[3][3], const float s[3], float C[6]) {
	int xq[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float e[3];   // 3시그마 타원체를 덮는 상자 반폭
	for (int k = 0; k < 3; k++)
		e[k] = 3.0f * sqrtf(s[0] * s[0] * V[0][k] * V[0][k] + s[1] * s[1] * V[1][k] * V[1][k] + s[2] * s[2] * V[2][k] * V[2][k]);

	float W = 0, M[3] = { 0, 0, 0 };
	float Sxx = 0, Syy = 0, Szz = 0, Sxy = 0, Sxz = 0, Syz = 0;
	for (int a = 0; a < 3; a++) {
		int b = (a + 1) % 3, c = (a + 2) % 3;
		int Kb = (int)floorf(e[b]);
		int Kc = (int)floorf(e[c]);
		int i0 = (int)floorf(xq[a] - e[a]);
		int i1 = (int)floorf(xq[a] + e[a]);
		for (int pb = xq[b] - Kb; pb <= xq[b] + Kb; pb++)
			for (int pc = xq[c] - Kc; pc <= xq[c] + Kc; pc++) {
				if (pb < 0) continue; if (pb > DIM[b] - 1) continue;
				if (pc < 0) continue; if (pc > DIM[c] - 1) continue;
				int line = dLineBase(a) + pc * DIM[b] + pb;
				for (int k = lineStart[line]; k < lineStart[line + 1]; k++) {
					int i = linePos[k];
					if (i < i0) continue;
					if (i > i1) break;
					int q0[3];
					q0[a] = i; q0[b] = pb; q0[c] = pc;
					float r[3];
					r[0] = (float)(q0[0] - x); r[1] = (float)(q0[1] - y); r[2] = (float)(q0[2] - z);
					r[a] += 0.5f;
					float qm = 0;
					for (int m = 0; m < 3; m++) {
						float t = (r[0] * V[m][0] + r[1] * V[m][1] + r[2] * V[m][2]) / s[m];
						qm += t * t;
					}
					if (qm > 9.0f) continue;
					float wj = expf(-0.5f * qm);
					W += wj;
					M[0] += wj * r[0]; M[1] += wj * r[1]; M[2] += wj * r[2];
					Sxx += wj * r[0] * r[0]; Syy += wj * r[1] * r[1]; Szz += wj * r[2] * r[2];
					Sxy += wj * r[0] * r[1]; Sxz += wj * r[0] * r[2]; Syz += wj * r[1] * r[2];
				}
			}
	}
	if (W < 1e-6f) return W;
	float iW = 1.0f / W;
	float px = M[0] * iW, py = M[1] * iW, pz = M[2] * iW;
	C[0] = Sxx * iW - px * px;
	C[1] = Syy * iW - py * py;
	C[2] = Szz * iW - pz * pz;
	C[3] = Sxy * iW - px * py;
	C[4] = Sxz * iW - px * pz;
	C[5] = Syz * iW - py * pz;
	return W;
}

// 2단계 (통째) : 폭_k = st * sqrt(λk / λ1), 최소 sn.  가장 긴 축이 늘 st. 혼합 없음 (모양이 저절로 둥글어지거나 납작해짐)
__global__ void K_Step2Cov(const int* lineStart, const short* linePos, const float* covA, float* covB, int z,
	float sn, float st, int iterMax, float epsDeg, float* stat) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= VOLX * VOLY) return;
	int x = id % VOLX, y = id / VOLX;
	int idx = y * VOLX + x;
	const float* A = covA + idx * 6;
	float* B = covB + idx * 6;
	int nonzero = 0;
	for (int k = 0; k < 6; k++)
		if (A[k] != 0.0f) nonzero = 1;
	if (nonzero == 0) return;

	float ref[6];
	for (int k = 0; k < 6; k++) ref[k] = A[k];
	for (int it = 0; it < iterMax; it++) {
		float lam[3], E[3][3];
		int o[3];
		dEigSorted(ref, lam, E, o);
		float V[3][3], s[3];
		for (int m = 0; m < 3; m++) {
			for (int k = 0; k < 3; k++) V[m][k] = E[k][o[m]];
			float t = (lam[0] > 0.0f) ? lam[m] / lam[0] : 0.0f;
			if (t < 0.0f) t = 0.0f;            // 반올림으로 아주 작은 음수가 나올 때
			s[m] = fmaxf(sn, st * sqrtf(t));
		}
		float C[6];
		float W = dGatherEllip(lineStart, linePos, x, y, z, V, s, C);
		if (W < 1e-6f) return;
		for (int k = 0; k < 6; k++) B[k] = C[k];

		float lam1[3], E1[3][3];
		int o1[3];
		dEigSorted(C, lam1, E1, o1);
		float d = fabsf(E1[0][o1[2]] * V[2][0] + E1[1][o1[2]] * V[2][1] + E1[2][o1[2]] * V[2][2]);
		if (d > 1.0f) d = 1.0f;
		float angDeg = acosf(d) * 57.29578f;
		atomicAdd(&stat[2 * it], angDeg);
		atomicAdd(&stat[2 * it + 1], 1.0f);
		if (angDeg < epsDeg) break;
		for (int k = 0; k < 6; k++) ref[k] = C[k];
	}
}

// ==================== (exp4) 렌더 : 모든 방법이 같은 표면·같은 조명을 쓰고 법선만 다름 ====================
// 구조 : 방법마다 커널 하나 (커널 안에 방법을 고르는 분기 없음)
//   K_RenderCov  : 협대역 공분산 보간 -> 고유분해 (제안. v2 의 K_Render 와 같은 계산)
//   K_RenderNrm  : 협대역 법선 보간 (법선 저장 방식)
//   K_RenderCD   : 이진 볼륨 중앙차분
//   K_RenderG    : 가우시안 평활 볼륨 중앙차분
// 공통 부분은 __device__ 함수 셋 : dFindHit (교점 찾기) / dNormalCDbin (공통 예비 법선) / dShade (조명)

// 광선 시작점·방향으로 교점 찾기 (v2 K_Render 의 광선 전진 + 바이섹션 부분을 그대로 옮김). 교점이 있으면 1
__device__ int dFindHit(const unsigned char* vol, const unsigned char* bM, int x, int y,
	float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling, float hit[3]) {
	float w[3] = { w3.x, w3.y, w3.z };

	float RS[3];
	RS[0] = eye3.x + u3.x * (x - WIDTH * 0.5f) * supersampling + v3.x * (y - HEIGHT * 0.5f) * supersampling;
	RS[1] = eye3.y + u3.y * (x - WIDTH * 0.5f) * supersampling + v3.y * (y - HEIGHT * 0.5f) * supersampling;
	RS[2] = eye3.z + u3.z * (x - WIDTH * 0.5f) * supersampling + v3.z * (y - HEIGHT * 0.5f) * supersampling;

	float t1, t2;
	t1 = -RS[0] / w[0]; t2 = ((VOLX - 1) - RS[0]) / w[0];
	float xm = fminf(t1, t2), xM = fmaxf(t1, t2);
	t1 = -RS[1] / w[1]; t2 = ((VOLY - 1) - RS[1]) / w[1];
	float ym = fminf(t1, t2), yM = fmaxf(t1, t2);
	t1 = -RS[2] / w[2]; t2 = ((VOLZ - 1) - RS[2]) / w[2];
	float zm = fminf(t1, t2), zM = fmaxf(t1, t2);
	float tm = fmaxf(fmaxf(xm, ym), zm);
	float tM = fminf(fminf(xM, yM), zM);

	if (tm < tM) {
		const float step = 0.5f;
		float tBefore = tm;
		float phiBefore = dPhi(vol, RS[0] + w[0] * tm, RS[1] + w[1] * tm, RS[2] + w[2] * tm);
		for (float t = tm; t < tM; t = t + step) {
			float p[3] = { RS[0] + w[0] * t, RS[1] + w[1] * t, RS[2] + w[2] * t };
			if (dIsOutside(p[0], p[1], p[2])) continue;

			int bx = ((int)p[0]) >> BSHIFT, by = ((int)p[1]) >> BSHIFT, bz = ((int)p[2]) >> BSHIFT;
			if (bM[(bz * BY_COUNT + by) * BX_COUNT + bx] == 0) {
				float jump = 0;
				int nbx, nby, nbz;
				do {
					jump += 1.0f;
					nbx = ((int)(p[0] + w[0] * jump)) >> BSHIFT;
					nby = ((int)(p[1] + w[1] * jump)) >> BSHIFT;
					nbz = ((int)(p[2] + w[2] * jump)) >> BSHIFT;
				} while (nbx == bx && nby == by && nbz == bz);
				t = t + (jump - step);
				tBefore = t;
				phiBefore = dPhi(vol, RS[0] + w[0] * t, RS[1] + w[1] * t, RS[2] + w[2] * t);
				continue;
			}

			float phi = dPhi(vol, p[0], p[1], p[2]);
			if (phiBefore * phi < 0.0f || (phi == 0.0f && phiBefore != 0.0f)) {
				float a[3] = { RS[0] + w[0] * tBefore, RS[1] + w[1] * tBefore, RS[2] + w[2] * tBefore };
				float b[3] = { p[0], p[1], p[2] };
				if (phiBefore > 0.0f) {
					for (int k = 0; k < 3; k++) { float tmp = a[k]; a[k] = b[k]; b[k] = tmp; }
				}
				for (int it = 0; it < 10; it++) {
					float m[3] = { (a[0] + b[0]) * 0.5f, (a[1] + b[1]) * 0.5f, (a[2] + b[2]) * 0.5f };
					if (dPhi(vol, m[0], m[1], m[2]) < 0.0f) { a[0] = m[0]; a[1] = m[1]; a[2] = m[2]; }
					else { b[0] = m[0]; b[1] = m[1]; b[2] = m[2]; }
				}
				hit[0] = (a[0] + b[0]) * 0.5f; hit[1] = (a[1] + b[1]) * 0.5f; hit[2] = (a[2] + b[2]) * 0.5f;
				return 1;
			}
			tBefore = t;
			phiBefore = phi;
		}
	}
	return 0;
}

// 이진 볼륨 중앙차분 법선 (v2 K_Render 의 예비 법선과 같음). 중앙차분 방법의 법선이기도 함
// (exp4 수정) 중앙차분은 교점에서 ±1 칸을 읽는다. 교점이 볼륨 경계 1칸 안이면 볼륨 밖을 읽게 되므로 표본 위치를 볼륨 안으로 자름
//  자르는 범위 [0, VOL-1-0.001] : dDensity 가 (ix, ix+1) 을 읽으므로 ix+1 <= VOL-1 이 되게
__device__ float dClampX(float p) { return fminf(fmaxf(p, 0.0f), (float)(VOLX - 1) - 0.001f); }
__device__ float dClampY(float p) { return fminf(fmaxf(p, 0.0f), (float)(VOLY - 1) - 0.001f); }
__device__ float dClampZ(float p) { return fminf(fmaxf(p, 0.0f), (float)(VOLZ - 1) - 0.001f); }

__device__ void dNormalCDbin(const unsigned char* vol, const float hit[3], float N[3]) {
	N[0] = (dDensity(vol, dClampX(hit[0] + 1), hit[1], hit[2]) - dDensity(vol, dClampX(hit[0] - 1), hit[1], hit[2])) * 0.5f;
	N[1] = (dDensity(vol, hit[0], dClampY(hit[1] + 1), hit[2]) - dDensity(vol, hit[0], dClampY(hit[1] - 1), hit[2])) * 0.5f;
	N[2] = (dDensity(vol, hit[0], hit[1], dClampZ(hit[2] + 1)) - dDensity(vol, hit[0], hit[1], dClampZ(hit[2] - 1))) * 0.5f;
	float len = sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
	if (len > 0.0f) { N[0] /= len; N[1] /= len; N[2] /= len; }
}

// 법선 -> 색 (v2 K_Render 의 조명 부분을 그대로 옮김)
__device__ void dShade(float N[3], float3 w3, float col[3]) {
	float w[3] = { w3.x, w3.y, w3.z };
	float Vw[3] = { -w[0], -w[1], -w[2] };
	if (N[0] * Vw[0] + N[1] * Vw[1] + N[2] * Vw[2] < 0.0f) { N[0] = -N[0]; N[1] = -N[1]; N[2] = -N[2]; }

	float L[3] = { -w[0], -w[1] + 0.3f, -w[2] };
	float lenL = sqrtf(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
	L[0] /= lenL; L[1] /= lenL; L[2] /= lenL;
	float H[3] = { L[0] + Vw[0], L[1] + Vw[1], L[2] + Vw[2] };
	float lenH = sqrtf(H[0] * H[0] + H[1] * H[1] + H[2] * H[2]);
	H[0] /= lenH; H[1] /= lenH; H[2] /= lenH;
	float NL = fabsf(N[0] * L[0] + N[1] * L[1] + N[2] * L[2]);
	float NH = fabsf(N[0] * H[0] + N[1] * H[1] + N[2] * H[2]);

	float rgb[3] = { 0.9f, 0.85f, 0.8f };
	float Ks[3] = { 1.2f, 0.8f, 0.8f };
	float Ia = 0.25f, Id = 0.5f, Is = 0.9f;
	float spec = powf(NH, 30.0f);
	for (int k = 0; k < 3; k++) {
		float I = Ia * rgb[k] * 0.8f + Id * rgb[k] * NL + Is * Ks[k] * spec;
		col[k] = fminf(fmaxf(I, 0.0f), 1.0f);
	}
}

__device__ void dWrite(unsigned char* img, int id, const float col[3]) {
	img[id * 3 + 0] = (unsigned char)(int)(col[0] * 255);
	img[id * 3 + 1] = (unsigned char)(int)(col[1] * 255);
	img[id * 3 + 2] = (unsigned char)(int)(col[2] * 255);
}

// (국제v2) 제안의 법선 : 8이웃 협대역 공분산을 삼선형 가중합 -> 최소 고유값의 고유벡터. 쓸 공분산이 없으면 이진 중앙차분 (폴백) -> 반환 1
//  (K_RenderCov 본문에서 떼어냄, 계산은 같음)
__device__ int dNormalCov(const unsigned char* vol, const int* idx, const float* covP, const float hit[3], float N[3]) {
	int ix = (int)hit[0], iy = (int)hit[1], iz = (int)hit[2];
	float fx = hit[0] - ix, fy = hit[1] - iy, fz = hit[2] - iz;
	float S[6] = { 0, 0, 0, 0, 0, 0 };
	float wsum = 0.0f;
	for (int dz = 0; dz < 2; dz++)
		for (int dy = 0; dy < 2; dy++)
			for (int dx = 0; dx < 2; dx++) {
				int vi = ((iz + dz) * VOLY + (iy + dy)) * VOLX + (ix + dx);
				if (idx[vi] < 0) continue;
				const float* c = covP + idx[vi] * 6;
				int nonzero = 0;
				for (int k = 0; k < 6; k++)
					if (c[k] != 0.0f) nonzero = 1;
				if (nonzero == 0) continue;
				float tri = ((dx == 1) ? fx : 1 - fx) * ((dy == 1) ? fy : 1 - fy) * ((dz == 1) ? fz : 1 - fz);
				float tr = c[0] + c[1] + c[2];
				if (tr <= 0.0f) continue;
				for (int k = 0; k < 6; k++) S[k] += tri * c[k];
				wsum += tri;
			}
	if (wsum > 0.0f) {
		float lamS[3], ES[3][3];
		int oS[3];
		dEigSorted(S, lamS, ES, oS);
		N[0] = ES[0][oS[2]]; N[1] = ES[1][oS[2]]; N[2] = ES[2][oS[2]];
		return 0;
	}
	dNormalCDbin(vol, hit, N);
	return 1;
}

// 제안 렌더. (국제v2 0-2) markFallback = 1 이면 폴백 화소를 빨강 (1,0,0) 으로 칠함. fbCount[0] += 폴백 화소 수
__global__ void K_RenderCov(const unsigned char* vol, const unsigned char* bM, const int* idx, const float* covP, unsigned char* img,
	float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling, int markFallback, int* fbCount) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float col[3] = { 0, 0, 0 };
	float hit[3];
	if (dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) {
		float N[3];
		int fb = dNormalCov(vol, idx, covP, hit, N);
		dShade(N, w3, col);
		if (fb) {
			atomicAdd(fbCount, 1);
			if (markFallback) { col[0] = 1.0f; col[1] = 0.0f; col[2] = 0.0f; }
		}
	}
	dWrite(img, id, col);
}

// 법선 저장 방식 : 8이웃 협대역 법선을 각각 시선 쪽으로 부호를 맞춘 뒤 삼선형 가중합 -> 정규화 (식 (3))
__global__ void K_RenderNrm(const unsigned char* vol, const unsigned char* bM, const int* idx, const float* nrmP, unsigned char* img,
	float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float col[3] = { 0, 0, 0 };
	float hit[3];
	if (dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) {
		float Vw[3] = { -w3.x, -w3.y, -w3.z };
		int ix = (int)hit[0], iy = (int)hit[1], iz = (int)hit[2];
		float fx = hit[0] - ix, fy = hit[1] - iy, fz = hit[2] - iz;
		float Ns[3] = { 0, 0, 0 };
		float wsum = 0.0f;
		for (int dz = 0; dz < 2; dz++)
			for (int dy = 0; dy < 2; dy++)
				for (int dx = 0; dx < 2; dx++) {
					int vi = ((iz + dz) * VOLY + (iy + dy)) * VOLX + (ix + dx);
					if (idx[vi] < 0) continue;
					const float* n = nrmP + idx[vi] * 3;
					if (n[0] == 0.0f && n[1] == 0.0f && n[2] == 0.0f) continue;   // 공분산이 0 이었던 격자점 (공분산 쪽과 같은 건너뜀)
					float tri = ((dx == 1) ? fx : 1 - fx) * ((dy == 1) ? fy : 1 - fy) * ((dz == 1) ? fz : 1 - fz);
					float s = (n[0] * Vw[0] + n[1] * Vw[1] + n[2] * Vw[2] < 0.0f) ? -1.0f : 1.0f;   // 부호 s_k : 시선 쪽으로
					Ns[0] += tri * s * n[0]; Ns[1] += tri * s * n[1]; Ns[2] += tri * s * n[2];
					wsum += tri;
				}
		float N[3];
		float len = sqrtf(Ns[0] * Ns[0] + Ns[1] * Ns[1] + Ns[2] * Ns[2]);
		if (wsum > 0.0f && len > 0.0f) { N[0] = Ns[0] / len; N[1] = Ns[1] / len; N[2] = Ns[2] / len; }
		else dNormalCDbin(vol, hit, N);
		dShade(N, w3, col);
	}
	dWrite(img, id, col);
}

// 중앙차분 : 이진 볼륨에서 바로 (전처리 없음)
__global__ void K_RenderCD(const unsigned char* vol, const unsigned char* bM, unsigned char* img,
	float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float col[3] = { 0, 0, 0 };
	float hit[3];
	if (dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) {
		float N[3];
		dNormalCDbin(vol, hit, N);
		dShade(N, w3, col);
	}
	dWrite(img, id, col);
}

// 평활 볼륨(float)의 삼선형 보간
__device__ float dDensityF(const float* g, float px, float py, float pz) {
	int ix = (int)px, iy = (int)py, iz = (int)pz;
	float wx = px - ix, wy = py - iy, wz = pz - iz;
	int i000 = (iz * VOLY + iy) * VOLX + ix;
	int DX = 1, DY = VOLX, DZ = VOLX * VOLY;
	return g[i000] * (1 - wx) * (1 - wy) * (1 - wz)
		+ g[i000 + DX] * (wx) * (1 - wy) * (1 - wz)
		+ g[i000 + DY] * (1 - wx) * (wy) * (1 - wz)
		+ g[i000 + DX + DY] * (wx) * (wy) * (1 - wz)
		+ g[i000 + DZ] * (1 - wx) * (1 - wy) * (wz)
		+g[i000 + DZ + DX] * (wx) * (1 - wy) * (wz)
		+g[i000 + DZ + DY] * (1 - wx) * (wy) * (wz)
		+g[i000 + DZ + DX + DY] * (wx) * (wy) * (wz);
}

// 가우시안 : 평활 볼륨에서 중앙차분 (표면 위치는 이진 볼륨 그대로)
__global__ void K_RenderG(const unsigned char* vol, const unsigned char* bM, const float* g, unsigned char* img,
	float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float col[3] = { 0, 0, 0 };
	float hit[3];
	if (dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) {
		float N[3];
		N[0] = (dDensityF(g, dClampX(hit[0] + 1), hit[1], hit[2]) - dDensityF(g, dClampX(hit[0] - 1), hit[1], hit[2])) * 0.5f;
		N[1] = (dDensityF(g, hit[0], dClampY(hit[1] + 1), hit[2]) - dDensityF(g, hit[0], dClampY(hit[1] - 1), hit[2])) * 0.5f;
		N[2] = (dDensityF(g, hit[0], hit[1], dClampZ(hit[2] + 1)) - dDensityF(g, hit[0], hit[1], dClampZ(hit[2] - 1))) * 0.5f;
		float len = sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
		if (len > 0.0f) { N[0] /= len; N[1] /= len; N[2] /= len; }
		dShade(N, w3, col);
	}
	dWrite(img, id, col);
}

// ==================== (국제v2 0-1) 정량 평가 ====================
// 실수 볼륨 g 의 교점 중앙차분 그래디언트 (K_RenderG 와 같은 식). 반환 = 정규화 전 길이
__device__ float dGradF(const float* g, const float hit[3], float N[3]) {
	N[0] = (dDensityF(g, dClampX(hit[0] + 1), hit[1], hit[2]) - dDensityF(g, dClampX(hit[0] - 1), hit[1], hit[2])) * 0.5f;
	N[1] = (dDensityF(g, hit[0], dClampY(hit[1] + 1), hit[2]) - dDensityF(g, hit[0], dClampY(hit[1] - 1), hit[2])) * 0.5f;
	N[2] = (dDensityF(g, hit[0], hit[1], dClampZ(hit[2] + 1)) - dDensityF(g, hit[0], hit[1], dClampZ(hit[2] - 1))) * 0.5f;
	float len = sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
	if (len > 0.0f) { N[0] /= len; N[1] /= len; N[2] /= len; }
	return len;
}

// 두 법선 사이 각 (도, 부호 무관)
__device__ float dAngDeg(const float a[3], const float b[3]) {
	float d = fabsf(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
	if (d > 1.0f) d = 1.0f;
	return acosf(d) * 57.29578f;
}

// 화소마다 기준 법선 (평활한 원본 CT 의 중앙차분) 과의 각. 교점 없음 또는 기준 그래디언트 길이 <= refMin -> -1
__global__ void K_EvalCov(const unsigned char* vol, const unsigned char* bM, const int* idx, const float* covP, const float* ref, float refMin,
	float* ang, float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float hit[3];
	ang[id] = -1.0f;
	if (!dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) return;
	float R[3], N[3];
	if (dGradF(ref, hit, R) <= refMin) return;
	dNormalCov(vol, idx, covP, hit, N);
	ang[id] = dAngDeg(N, R);
}
__global__ void K_EvalG(const unsigned char* vol, const unsigned char* bM, const float* g, const float* ref, float refMin,
	float* ang, float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float hit[3];
	ang[id] = -1.0f;
	if (!dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) return;
	float R[3], N[3];
	if (dGradF(ref, hit, R) <= refMin) return;
	dGradF(g, hit, N);
	ang[id] = dAngDeg(N, R);
}
__global__ void K_EvalCD(const unsigned char* vol, const unsigned char* bM, const float* ref, float refMin,
	float* ang, float3 eye3, float3 u3, float3 v3, float3 w3, float supersampling) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= WIDTH * HEIGHT) return;
	int x = id % WIDTH, y = id / WIDTH;
	float hit[3];
	ang[id] = -1.0f;
	if (!dFindHit(vol, bM, x, y, eye3, u3, v3, w3, supersampling, hit)) return;
	float R[3], N[3];
	if (dGradF(ref, hit, R) <= refMin) return;
	dNormalCDbin(vol, hit, N);
	ang[id] = dAngDeg(N, R);
}

// ==================== (exp4) 전처리 보조 커널 ====================
// 협대역 공분산 -> 법선 (최소 고유값의 고유벡터). 공분산이 전부 0 이면 법선도 0 (렌더에서 건너뜀)
__global__ void K_CovToNrm(const float* covP, float* nrmP, int nBand) {
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= nBand) return;
	const float* c = covP + id * 6;
	float* n = nrmP + id * 3;
	int nonzero = 0;
	for (int k = 0; k < 6; k++)
		if (c[k] != 0.0f) nonzero = 1;
	if (nonzero == 0) { n[0] = 0; n[1] = 0; n[2] = 0; return; }
	float lam[3], E[3][3];
	int o[3];
	dEigSorted(c, lam, E, o);
	n[0] = E[0][o[2]]; n[1] = E[1][o[2]]; n[2] = E[2][o[2]];
}

// 이진 볼륨 -> float
__global__ void K_ToFloat(const unsigned char* vol, float* g, size_t n) {
	size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= n) return;
	g[id] = (float)vol[id];
}

// 한 축 가우시안 평활 (반경 R, 폭 sigma, 가중치 합으로 나눔, 볼륨 밖은 가장자리 값)
__global__ void K_Blur1D(const float* src, float* dst, int axis, int R, float sigma) {
	size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= (size_t)VOLX * VOLY * VOLZ) return;
	int x = (int)(id % VOLX), y = (int)((id / VOLX) % VOLY), z = (int)(id / ((size_t)VOLX * VOLY));
	int q[3] = { x, y, z };
	int DIM[3] = { VOLX, VOLY, VOLZ };
	float inv2s2 = 1.0f / (2.0f * sigma * sigma);
	float sum = 0.0f, wsum = 0.0f;
	for (int k = -R; k <= R; k++) {
		int p[3] = { q[0], q[1], q[2] };
		p[axis] += k;
		if (p[axis] < 0) p[axis] = 0;
		if (p[axis] > DIM[axis] - 1) p[axis] = DIM[axis] - 1;
		float wk = expf(-(float)(k * k) * inv2s2);
		sum += wk * src[((size_t)p[2] * VOLY + p[1]) * VOLX + p[0]];
		wsum += wk;
	}
	dst[id] = sum / wsum;
}

// ==================== (국제v2 1-5) Whitaker 제약 평활 ====================
// phi0 = 2b - 1 (안쪽 +1, 바깥 -1)
__global__ void K_InitPhi(const unsigned char* vol, float* phi, size_t n) {
	size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= n) return;
	phi[id] = 2.0f * vol[id] - 1.0f;
}
// 한 반복 : phi += dt * |grad phi| * 곡률 (= dt * num / |grad|^2), 안쪽 >= 0 / 바깥 <= 0 으로 자름. 볼륨 밖 이웃은 가장자리 값
__global__ void K_WhitStep(const float* p, float* q, const unsigned char* vol, float dt) {
	size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= (size_t)VOLX * VOLY * VOLZ) return;
	int x = (int)(id % VOLX), y = (int)((id / VOLX) % VOLY), z = (int)(id / ((size_t)VOLX * VOLY));
	int xm = x > 0 ? x - 1 : 0, xp = x < VOLX - 1 ? x + 1 : VOLX - 1;
	int ym = y > 0 ? y - 1 : 0, yp = y < VOLY - 1 ? y + 1 : VOLY - 1;
	int zm = z > 0 ? z - 1 : 0, zp = z < VOLZ - 1 ? z + 1 : VOLZ - 1;
#define PH(i, j, k) p[((size_t)(k) * VOLY + (j)) * VOLX + (i)]
	float c = PH(x, y, z);
	float fx = (PH(xp, y, z) - PH(xm, y, z)) * 0.5f, fy = (PH(x, yp, z) - PH(x, ym, z)) * 0.5f, fz = (PH(x, y, zp) - PH(x, y, zm)) * 0.5f;
	float fxx = PH(xp, y, z) - 2 * c + PH(xm, y, z), fyy = PH(x, yp, z) - 2 * c + PH(x, ym, z), fzz = PH(x, y, zp) - 2 * c + PH(x, y, zm);
	float fxy = (PH(xp, yp, z) - PH(xp, ym, z) - PH(xm, yp, z) + PH(xm, ym, z)) * 0.25f;
	float fxz = (PH(xp, y, zp) - PH(xp, y, zm) - PH(xm, y, zp) + PH(xm, y, zm)) * 0.25f;
	float fyz = (PH(x, yp, zp) - PH(x, yp, zm) - PH(x, ym, zp) + PH(x, ym, zm)) * 0.25f;
#undef PH
	float g2 = fx * fx + fy * fy + fz * fz;
	float num = fxx * (fy * fy + fz * fz) + fyy * (fx * fx + fz * fz) + fzz * (fx * fx + fy * fy) - 2 * fx * fy * fxy - 2 * fx * fz * fxz - 2 * fy * fz * fyz;
	float v = c + dt * num / (g2 + 1e-6f);
	if (vol[id]) { if (v < 0) v = 0; }
	else { if (v > 0) v = 0; }
	q[id] = v;
}

// ==================== 창구 함수 ====================
void GpuSetDim(int volx, int voly, int volz, int byCount, int bxCount) {
	cudaMemcpyToSymbol(VOLX, &volx, sizeof(int));
	cudaMemcpyToSymbol(VOLY, &voly, sizeof(int));
	cudaMemcpyToSymbol(VOLZ, &volz, sizeof(int));
	cudaMemcpyToSymbol(BY_COUNT, &byCount, sizeof(int));
	cudaMemcpyToSymbol(BX_COUNT, &bxCount, sizeof(int));
	hVOLX = volx; hVOLY = voly;
}
void GpuLineCount(const unsigned char* d_vol, int* d_lineCount, int nLines) {
	K_LineCount << <(nLines + 255) / 256, 256 >> > (d_vol, d_lineCount, nLines);
}
void GpuLineFill(const unsigned char* d_vol, const int* d_lineStart, short* d_linePos, int nLines) {
	K_LineFill << <(nLines + 255) / 256, 256 >> > (d_vol, d_lineStart, d_linePos, nLines);
}
void GpuStep1(const int* d_lineStart, const short* d_linePos, float* d_Aslice, int z, int R, float sigma) {
	int n = hVOLX * hVOLY;
	K_Step1 << <(n + 255) / 256, 256 >> > (d_lineStart, d_linePos, d_Aslice, z, R, sigma);
}
void GpuStep2(const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg, float* d_stat) {
	int n = hVOLX * hVOLY;
	K_Step2 << <(n + 255) / 256, 256 >> > (d_lineStart, d_linePos, d_Aslice, d_Bslice, z, sn, st, sr, rhoLo, rhoHi, iterMax, epsDeg, d_stat);
}
void GpuCovToNrm(const float* d_cov, float* d_nrm, int nBand) {
	K_CovToNrm << <(nBand + 255) / 256, 256 >> > (d_cov, d_nrm, nBand);
}
void GpuToFloat(const unsigned char* d_vol, float* d_g, size_t n) {
	K_ToFloat << <(unsigned)((n + 255) / 256), 256 >> > (d_vol, d_g, n);
}
void GpuBlur1D(const float* d_src, float* d_dst, int axis, int R, float sigma, size_t n) {
	K_Blur1D << <(unsigned)((n + 255) / 256), 256 >> > (d_src, d_dst, axis, R, sigma);
}

// 렌더 창구 : 방법마다 하나
static float3 F3(const float a[3]) { return make_float3(a[0], a[1], a[2]); }
void GpuRenderCov(const unsigned char* d_vol, const unsigned char* d_bM, const int* d_idx, const float* d_cov, unsigned char* d_img,
	const float* e, const float* u, const float* v, const float* w, float pix, int markFallback, int* d_fbCount) {   // (국제v2) 폴백 표시
	K_RenderCov << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_idx, d_cov, d_img, F3(e), F3(u), F3(v), F3(w), pix, markFallback, d_fbCount);
}
void GpuRenderNrm(const unsigned char* d_vol, const unsigned char* d_bM, const int* d_idx, const float* d_nrm, unsigned char* d_img,
	const float* e, const float* u, const float* v, const float* w, float pix) {
	K_RenderNrm << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_idx, d_nrm, d_img, F3(e), F3(u), F3(v), F3(w), pix);
}
void GpuRenderCD(const unsigned char* d_vol, const unsigned char* d_bM, unsigned char* d_img,
	const float* e, const float* u, const float* v, const float* w, float pix) {
	K_RenderCD << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_img, F3(e), F3(u), F3(v), F3(w), pix);
}
void GpuRenderG(const unsigned char* d_vol, const unsigned char* d_bM, const float* d_g, unsigned char* d_img,
	const float* e, const float* u, const float* v, const float* w, float pix) {
	K_RenderG << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_g, d_img, F3(e), F3(u), F3(v), F3(w), pix);
}
// ==================== (국제v2) 창구 함수 추가 ====================
// 1-4 사전 패스 (장 z) : 스레드 수 = VOLY + VOLX + VOLX*VOLY
void GpuPointNormal(const int* d_lineStart, const short* d_linePos, const float* d_Aprev, const float* d_Acur, int z, float* d_pointN) {
	int n = hVOLY + hVOLX + hVOLX * hVOLY;
	K_PointNormal << <(n + 255) / 256, 256 >> > (d_lineStart, d_linePos, d_Aprev, d_Acur, z, d_pointN);
}
// 1-4 세부 모드 2단계 (장 z)
void GpuStep2Detail(const int* d_lineStart, const short* d_linePos, const float* d_pointN, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg,
	float tau2, int bilIter, float fbLo, float fbHi, float gLo, float gHi, float* d_stat, int iterCap) {
	int n = hVOLX * hVOLY;
	K_Step2Detail << <(n + 255) / 256, 256 >> > (d_lineStart, d_linePos, d_pointN, d_Aslice, d_Bslice, z, sn, st, sr, rhoLo, rhoHi, iterMax, epsDeg,
		tau2, bilIter, fbLo, fbHi, gLo, gHi, d_stat, iterCap);
}
// 0-1 평가 : 화소마다 각도 (도), 교점 없음 / 기준 그래디언트 약함 = -1
void GpuEvalCov(const unsigned char* d_vol, const unsigned char* d_bM, const int* d_idx, const float* d_cov, const float* d_ref, float refMin, float* d_ang,
	const float* e, const float* u, const float* v, const float* w, float pix) {
	K_EvalCov << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_idx, d_cov, d_ref, refMin, d_ang, F3(e), F3(u), F3(v), F3(w), pix);
}
void GpuEvalG(const unsigned char* d_vol, const unsigned char* d_bM, const float* d_g, const float* d_ref, float refMin, float* d_ang,
	const float* e, const float* u, const float* v, const float* w, float pix) {
	K_EvalG << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_g, d_ref, refMin, d_ang, F3(e), F3(u), F3(v), F3(w), pix);
}
void GpuEvalCD(const unsigned char* d_vol, const unsigned char* d_bM, const float* d_ref, float refMin, float* d_ang,
	const float* e, const float* u, const float* v, const float* w, float pix) {
	K_EvalCD << <(WIDTH * HEIGHT + 255) / 256, 256 >> > (d_vol, d_bM, d_ref, refMin, d_ang, F3(e), F3(u), F3(v), F3(w), pix);
}
// 1-5 Whitaker
void GpuInitPhi(const unsigned char* d_vol, float* d_phi, size_t n) {
	K_InitPhi << <(unsigned)((n + 255) / 256), 256 >> > (d_vol, d_phi, n);
}
void GpuWhitStep(const float* d_p, float* d_q, const unsigned char* d_vol, float dt, size_t n) {
	K_WhitStep << <(unsigned)((n + 255) / 256), 256 >> > (d_p, d_q, d_vol, dt);
}
// (국제v3) Q, D
void GpuStep2Shape(const unsigned char* d_vol, const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, float sr, float rhoLo, float rhoHi, int iterMax, float epsDeg, int gate, float stMax, float* d_stat, int iterCap) {
	int n = hVOLX * hVOLY;
	K_Step2Shape << <(n + 255) / 256, 256 >> > (d_vol, d_lineStart, d_linePos, d_Aslice, d_Bslice, z, sn, st, sr, rhoLo, rhoHi, iterMax, epsDeg, gate, stMax, d_stat, iterCap);
}
// (국제v3) 통째
void GpuStep2Cov(const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	float sn, float st, int iterMax, float epsDeg, float* d_stat) {
	int n = hVOLX * hVOLY;
	K_Step2Cov << <(n + 255) / 256, 256 >> > (d_lineStart, d_linePos, d_Aslice, d_Bslice, z, sn, st, iterMax, epsDeg, d_stat);
}

// (국제v6) 면 위 기준점 + 양쪽 넘침 게이트
void GpuStep2Face(const unsigned char* d_vol, const int* d_lineStart, const short* d_linePos, const float* d_Aslice, float* d_Bslice, int z,
	int R1, float sigma1, float sn, float st, float stSmall, int iterMax, float epsDeg, int mode, float* d_stat, int iterCap) {
	int n = hVOLX * hVOLY;
	K_Step2Face << <(n + 255) / 256, 256 >> > (d_vol, d_lineStart, d_linePos, d_Aslice, d_Bslice, z, R1, sigma1, sn, st, stSmall, iterMax, epsDeg, mode, d_stat, iterCap);
}