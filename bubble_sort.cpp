#include <iostream>
#include <omp.h>
using namespace std;

int main() {
    int a[] = {5, 3, 8, 4, 2};
    int n = 5;
    double start, end;

    // Sequential Bubble Sort
    start = omp_get_wtime();
    for (int i = 0; i < n-1; i++) {
        for (int j = 0; j < n-i-1; j++) {
            if (a[j] > a[j+1])
                swap(a[j], a[j+1]);
        }
    }
    end = omp_get_wtime();
    cout << "Seq Time: " << end - start << endl;

    // Reset array
    int b[] = {5, 3, 8, 4, 2};

    // Parallel Bubble Sort
    start = omp_get_wtime();
    for (int i = 0; i < n; i++) {

        #pragma omp parallel for
        for (int j = 0; j < n-1; j += 2) {
            if (b[j] > b[j+1])
                swap(b[j], b[j+1]);
        }

        #pragma omp parallel for
        for (int j = 1; j < n-1; j += 2) {
            if (b[j] > b[j+1])
                swap(b[j], b[j+1]);
        }
    }
    end = omp_get_wtime();
    cout << "Par Time: " << end - start << endl;
}