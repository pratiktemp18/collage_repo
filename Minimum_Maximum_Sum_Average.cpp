#include <iostream>
#include <omp.h>
using namespace std;

int main() {
    int a[] = {5, 3, 8, 4, 2};
    int n = 5;

    int sum = 0, min = a[0], max = a[0];

    #pragma omp parallel for reduction(+:sum) reduction(min:min) reduction(max:max)
    for (int i = 0; i < n; i++) {
        sum += a[i];
        if (a[i] < min) min = a[i];
        if (a[i] > max) max = a[i];
    }

    cout << "Sum = " << sum << endl;
    cout << "Min = " << min << endl;
    cout << "Max = " << max << endl;
    cout << "Avg = " << (float)sum / n;
}