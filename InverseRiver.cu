#include <fstream>
#include <curand_kernel.h>

// code by Jormun 20260614

#define N0 400
#define N1 100
#define P 3
#define T 10000

struct cubit
{
    cubit *idx[4] = {nullptr, nullptr, nullptr, nullptr};
    int flg = 0;
    float f[3][P][P], w[P][P] = {1.0 / 36.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 9.0, 4.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 9.0, 1.0 / 36.0};
    float rho, ux, uy, omega, tau = 0.53;
};

struct block
{
    cubit cbt[N0][N1];

    void csview(int interval)
    {
        static int timing = -1;
        ++timing;
        if (timing % interval)
            return;
        std::string file, title = "x,y,z,u,w";
        if (timing > 99999)
            file = "view_99999.csv";
        else if (timing > 9999)
            file = "view_" + std::to_string(timing) + ".csv";
        else if (timing > 999)
            file = "view_0" + std::to_string(timing) + ".csv";
        else if (timing > 99)
            file = "view_00" + std::to_string(timing) + ".csv";
        else if (timing > 9)
            file = "view_000" + std::to_string(timing) + ".csv";
        else
            file = "view_0000" + std::to_string(timing) + ".csv";
        std::ofstream pen(file, std::ios::out | std::ios::trunc);
        pen << title << std::endl;
        for (int n1 = 0; n1 < N1; ++n1)
            for (int n0 = 0; n0 < N0; ++n0)
                pen << n0 << ',' << n1 << ',' << 0 << ',' << sqrt(cbt[n0][n1].ux * cbt[n0][n1].ux + cbt[n0][n1].uy * cbt[n0][n1].uy) << ',' << cbt[n0][n1].omega << std::endl;
    }
};

__global__ void construct(block *blk)
{
    cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y];
    curandState state;
    curand_init(blockIdx.x, blockIdx.y, 0, &state);
    cbt.f[0][threadIdx.x][threadIdx.y] = 1.0; //+ 0.01 * curand_uniform(&state);
    if (threadIdx.x == 2 && threadIdx.y == 1)
        cbt.f[0][threadIdx.x][threadIdx.y] = 2.3;
    if (threadIdx.x == 0 && threadIdx.y == 0)
    {
        cbt.idx[0] = &(blk->cbt[blockIdx.x - 1][blockIdx.y]), cbt.idx[1] = &(blk->cbt[blockIdx.x + 1][blockIdx.y]),
        cbt.idx[2] = &(blk->cbt[blockIdx.x][blockIdx.y - 1]), cbt.idx[3] = &(blk->cbt[blockIdx.x][blockIdx.y + 1]);
        // if (blockIdx.x == 0)
        //     cbt.idx[0] = &(blk->cbt[N0 - 1][blockIdx.y]);
        if (blockIdx.x == 0)
            cbt.idx[0] = &(blk->cbt[blockIdx.x][blockIdx.y]);
        // if (blockIdx.x == N0 - 1)
        //     cbt.idx[1] = &(blk->cbt[0][blockIdx.y]);
        if (blockIdx.x == N0 - 1)
            cbt.idx[1] = &(blk->cbt[blockIdx.x][blockIdx.y]);
        if (blockIdx.y == 0)
            cbt.idx[2] = &(blk->cbt[blockIdx.x][N1 - 1]);
        if (blockIdx.y == N1 - 1)
            cbt.idx[3] = &(blk->cbt[blockIdx.x][0]);

        if ((blockIdx.x - 50) * (blockIdx.x - 50) + (blockIdx.y - 50) * (blockIdx.y - 50) < 10 * 10)
            cbt.flg = 1;

        if ((blockIdx.x - 120) * (blockIdx.x - 120) + (blockIdx.y - 30) * (blockIdx.y - 30) < 8 * 8)
            cbt.flg = 1;

        if (180 < blockIdx.x && blockIdx.x < 200 && 60 < blockIdx.y && blockIdx.y < 70)
            cbt.flg = 1;

        {
            float ax = 298.0, ay = 17.0, bx = 290.0, by = 31.0, cx = 305.0, cy = 25.0, s, ab, ac, bc;
            s = 0.5 * abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay));
            ab = 0.5 * abs((bx - ax) * (blockIdx.y - ay) - (blockIdx.x - ax) * (by - ay));
            ac = 0.5 * abs((blockIdx.x - ax) * (cy - ay) - (cx - ax) * (blockIdx.y - ay));
            bc = 0.5 * abs((bx - blockIdx.x) * (cy - blockIdx.y) - (cx - blockIdx.x) * (by - blockIdx.y));
            if ((ab + ac + bc) * 0.9 < s)
                cbt.flg = 1;
        }
    }
}

__global__ void roll(block *blk)
{
    cubit *pass = &(blk->cbt[blockIdx.x][blockIdx.y]);
    if (threadIdx.x == 0)
        pass = pass->idx[1];
    if (threadIdx.x == 2)
        pass = pass->idx[0];
    if (threadIdx.y == 0)
        pass = pass->idx[3];
    if (threadIdx.y == 2)
        pass = pass->idx[2];
    blk->cbt[blockIdx.x][blockIdx.y].f[1][threadIdx.x][threadIdx.y] = pass->f[0][threadIdx.x][threadIdx.y];
}

__global__ void turn(block *blk)
{
    if (blk->cbt[blockIdx.x][blockIdx.y].flg == 1)
    {
        cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y];
        cbt.f[1][threadIdx.x][threadIdx.y] = cbt.f[0][2 - threadIdx.x][2 - threadIdx.y];
        cbt.ux = 0.0, cbt.uy = 0.0;
    }
}

__global__ void back(block *blk)
{
    blk->cbt[blockIdx.x][blockIdx.y].f[0][threadIdx.x][threadIdx.y] = blk->cbt[blockIdx.x][blockIdx.y].f[1][threadIdx.x][threadIdx.y];
}

__global__ void flows(block *blk)
{
    if (threadIdx.x == 0 && threadIdx.y == 0)
    {
        cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y];
        cbt.rho = 0.0;
        for (int j1 = 0; j1 < P; ++j1)
            for (int j0 = 0; j0 < P; ++j0)
                cbt.rho += cbt.f[0][j0][j1];
        cbt.ux = (cbt.f[0][2][0] + cbt.f[0][2][1] + cbt.f[0][2][2] - cbt.f[0][0][0] - cbt.f[0][0][1] - cbt.f[0][0][2]) / cbt.rho;
        cbt.uy = (cbt.f[0][0][2] + cbt.f[0][1][2] + cbt.f[0][2][2] - cbt.f[0][0][0] - cbt.f[0][1][0] - cbt.f[0][2][0]) / cbt.rho;
        cbt.omega = (cbt.idx[1]->uy - cbt.idx[0]->uy) - (cbt.idx[3]->ux - cbt.idx[2]->ux); ///
    }
}

__global__ void crash(block *blk)
{
    cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y];
    cbt.f[2][threadIdx.x][threadIdx.y] = cbt.rho * cbt.w[threadIdx.x][threadIdx.y] * (1.0 + 3.0 * ((threadIdx.x - 1.0) * cbt.ux + (threadIdx.y - 1.0) * cbt.uy) + 4.5 * ((threadIdx.x - 1.0) * cbt.ux + (threadIdx.y - 1.0) * cbt.uy) * ((threadIdx.x - 1.0) * cbt.ux + (threadIdx.y - 1.0) * cbt.uy) - 1.5 * (cbt.ux * cbt.ux + cbt.uy * cbt.uy));
    cbt.f[0][threadIdx.x][threadIdx.y] = cbt.f[0][threadIdx.x][threadIdx.y] - (1.0 / cbt.tau) * (cbt.f[0][threadIdx.x][threadIdx.y] - cbt.f[2][threadIdx.x][threadIdx.y]);
}

int main()
{
    dim3 B(N0, N1), G(P, P);
    block *blk_h = new block(), *blk_d;
    cudaMalloc((void **)&blk_d, sizeof(*blk_h)), cudaMemcpy(blk_d, blk_h, sizeof(*blk_h), cudaMemcpyHostToDevice);
    construct<<<B, G>>>(blk_d), cudaDeviceSynchronize();

    for (int t = 0; t <= T; ++t)
    {
        roll<<<B, G>>>(blk_d), back<<<B, G>>>(blk_d), flows<<<B, G>>>(blk_d);
        turn<<<B, G>>>(blk_d), back<<<B, G>>>(blk_d), crash<<<B, G>>>(blk_d);
        // cudaMemcpy(blk_h, blk_d, sizeof(*blk_d), cudaMemcpyDeviceToHost), blk_h->csview(50), cudaMemcpy(blk_d, blk_h, sizeof(*blk_h), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(blk_h, blk_d, sizeof(*blk_d), cudaMemcpyDeviceToHost), blk_h->csview(1), cudaMemcpy(blk_d, blk_h, sizeof(*blk_h), cudaMemcpyHostToDevice);
}